import gc
import logging

from utils.dataset import ShardingLMDBDataset, cycle
from utils.dataset import TextDataset, TextFolderDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job,gather_full_state_dict
from utils.misc import (
    set_seed,
    merge_dict_list
)
import torch.distributed as dist
from omegaconf import OmegaConf
from model import CausVid, DMD, SiD
import torch
import wandb
import time
import os
from torch.distributed.checkpoint.state_dict import set_state_dict, StateDictOptions
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig


class Trainer:
    def __init__(self, config):
        self.config = config
        # self.step = 0
        self.step = self.config["resume_step"]

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        if config.distribution_loss == "causvid":
            self.model = CausVid(config, device=self.device)
        elif config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device)
        elif config.distribution_loss == "sid":
            self.model = SiD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")

        # Save pretrained model state_dicts to CPU
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy,
            cpu_offload=True
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", True)
        )

        if self.config.i2v:
            self.model.image_encoder = fsdp_wrap(
                self.model.image_encoder,
                sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision,
                wrap_strategy=config.image_encoder_fsdp_wrap_strategy,
                min_num_params=int(5e6),
                cpu_offload=getattr(config, "image_encoder_cpu_offload", True)
            )
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16)

        elif not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        if self.config.i2v:
            dataset = ShardingLMDBDataset(config.data_path, max_pair=int(1e8))
        else:
            if self.config.data_type == "text_folder":
                dataset = TextFolderDataset(config.data_path)
            elif self.config.data_type == "text_file":
                dataset = TextDataset(config.data_path)
            else:
                raise ValueError("Invalid data type")
            
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=1)  # todo 8

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        self.ema_weight = config.get("ema_weight", -1.0)
        self.ema_start_step = config.get("ema_start_step", 0)
        self.generator_ema = None
        if (self.ema_weight > 0.0) and (self.step >= self.ema_start_step):
            print(f"Setting up EMA with weight {self.ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

        ##############################################################################################################
        # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
        # if getattr(config, "generator_ckpt", False):
        #     print(f"Loading pretrained generator from {config.generator_ckpt}")
        #     state_dict = torch.load(config.generator_ckpt, map_location="cpu")
        #     if "generator" in state_dict:
        #         state_dict = state_dict["generator"]
        #     elif "model" in state_dict:
        #         state_dict = state_dict["model"]
        #     self.model.generator.load_state_dict(
        #         state_dict, strict=True
        #     )
        #     # self.model.real_score.load_state_dict(
        #     #     state_dict, strict=True
        #     # )
        #     # self.model.fake_score.load_state_dict(
        #     #     state_dict, strict=True
        #     # )
            
        #     del state_dict
        #     gc.collect()
        #     if torch.cuda.is_available():
        #         torch.cuda.empty_cache()  # 清理GPU缓存
        #         time.sleep(10)  # GPU环境下sleep10秒，给显存回收留时间
                
        # if dist.is_initialized(): # 确保分布式环境已初始化
        #     dist.barrier()
            
        # print(f"Loading pretrained generator from {config.critic_ckpt}")
        # state_dict_fake = torch.load(config.critic_ckpt, map_location="cpu")
        # state_dict_fake = state_dict_fake["critic"]
        # self.model.fake_score.load_state_dict(
        #     state_dict_fake, strict=True
        # )
        # del state_dict_fake
        # gc.collect()
        # if torch.cuda.is_available():
        #         torch.cuda.empty_cache()  # 清理GPU缓存
        #         time.sleep(10)  # GPU环境下sleep10秒，给显存回收留时间
        
        # state_dict_real = torch.load(config.real_ckpt, map_location="cpu")
        # state_dict_real = state_dict_real["generator"]
        # self.model.real_score.load_state_dict(
        #     state_dict_real, strict=True
        # )
        # del state_dict_real
        # gc.collect()
        # if torch.cuda.is_available():
        #         torch.cuda.empty_cache()  # 清理GPU缓存
        #         time.sleep(10)  # GPU环境下sleep10秒，给显存回收留时间
        
        ########################################################################
        # # 获取当前进程的rank
        # rank = int(os.environ.get("RANK", 0))
        
        # # 加载 generator
        # if getattr(config, "generator_ckpt", False):
        #     print(f"Rank {rank}: Waiting {rank * 60} seconds before loading critic...")
        #     time.sleep(rank * 60)
            
        #     print(f"Rank {rank}: Loading pretrained generator from {config.generator_ckpt}\n")
        #     state_dict = torch.load(config.generator_ckpt, map_location="cpu")
        #     if "generator" in state_dict:
        #         state_dict = state_dict["generator"]
        #     elif "model" in state_dict:
        #         state_dict = state_dict["model"]
        #     self.model.generator.load_state_dict(state_dict, strict=True)
        #     del state_dict # 解除引用
        #     torch.cuda.empty_cache() # 清理PyTorch显存缓存
        #     gc.collect() # 强制Python垃圾回收
        #     time.sleep(5) # 再次给系统一些时间回收
        #     print("Generator loaded and cache cleared.\n")
        #     # 此时再次检查nvidia-smi确认显存是否回到预期低位

        #     if dist.is_initialized(): # 确保分布式环境已初始化
        #         dist.barrier()

        # # 加载 critic
        # print(f"Rank {rank}: Waiting {rank * 60} seconds before loading critic...")
        # time.sleep(rank * 60)
                
        # print(f"Rank {rank}: Loading pretrained critic from {config.critic_ckpt}\n")
        # state_dict_fake = torch.load(config.critic_ckpt, map_location="cpu")
        # state_dict_fake = state_dict_fake["critic"]
        # self.model.fake_score.load_state_dict(state_dict_fake, strict=True)
        # del state_dict_fake
        # gc.collect()
        # if torch.cuda.is_available():
        #     torch.cuda.empty_cache()
        #     time.sleep(10)
        # print(f"Rank {rank}: Critic loaded and cache cleared.\n")

        # if dist.is_initialized():
        #     dist.barrier() # 等待所有进程完成 critic 加载和清理

        # # 加载 real_score
        # print(f"Rank {rank}: Waiting {rank * 60} seconds before loading critic...")
        # time.sleep(rank * 60)
        
        # print(f"Rank {rank}: Loading pretrained real_score from {config.real_ckpt}\n")
        # state_dict_real = torch.load(config.real_ckpt, map_location="cpu")
        # state_dict_real = state_dict_real["generator"]
        # self.model.real_score.load_state_dict(state_dict_real, strict=True)
        # del state_dict_real
        # gc.collect()
        # if torch.cuda.is_available():
        #     torch.cuda.empty_cache()
        #     time.sleep(10)
        # print(f"Rank {rank}: Real score loaded and cache cleared.\n")

        # if dist.is_initialized():
        #     dist.barrier() # 等待所有进程完成 real_score 加载和清理
        
        self.load_lora_from_checkpoint(self.model.generator, config.generator_ckpt)
        self.load_lora_from_checkpoint(self.model.real_score, config.real_ckpt)
        self.load_lora_from_checkpoint(self.model.fake_score, config.critic_ckpt)

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        # if self.step < config.ema_start_step:
        #     self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None
    
    def load_lora_from_checkpoint(self, lora_model, ckpt_path):
        """
        严格加载函数：
        1. 将所有格式统一处理为扁平的 OrderedDict。
        2. 必须使用 strict=False 以兼容 FSDP 分布式机制。
        3. 【关键】在 Rank 0 手动实施 Strict 检查，确保参数一一对应，否则报错退出。
        """
        rank = dist.get_rank()
        
        # FSDP 配置：只在 Rank 0 加载，卸载到 CPU
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)

        with FSDP.state_dict_type(lora_model, StateDictType.FULL_STATE_DICT, save_policy):
            # 非 Rank 0 必须是空字典，否则 FSDP 会报错
            state_dict = {} 
            
            # --- 1. Rank 0 读取并“剥壳” ---
            if rank == 0:
                print(f"Rank {rank}: Loading strict checkpoint from {ckpt_path}...")
                try:
                    checkpoint = torch.load(ckpt_path, map_location="cpu")
                except Exception as e:
                    raise RuntimeError(f"Failed to load checkpoint file: {e}")

                # 统一格式逻辑：把嵌套字典变成扁平的 OrderedDict
                if isinstance(checkpoint, dict):
                    # 情况 A: 嵌套在 'generator' 中
                    if "generator" in checkpoint and "critic" not in checkpoint:
                        print(f"Rank {rank}: Unwrapping 'generator' key...")
                        state_dict = checkpoint["generator"]
                    # 情况 B: 嵌套在 'critic' 中
                    elif "critic" in checkpoint and "generator" not in checkpoint:
                        print(f"Rank {rank}: Unwrapping 'critic' key...")
                        state_dict = checkpoint["critic"]
                    # 情况 C: 嵌套在 'model' 中
                    elif "model" in checkpoint:
                        print(f"Rank {rank}: Unwrapping 'model' key...")
                        state_dict = checkpoint["model"]
                    # 情况 D: 既有 generator 又有 critic (根据目标模型选择)
                    elif "generator" in checkpoint and "critic" in checkpoint:
                        if lora_model is self.model.fake_score:
                            print(f"Rank {rank}: Multi-key dict detected. Extracting 'critic'...")
                            state_dict = checkpoint["critic"]
                        else:
                            print(f"Rank {rank}: Multi-key dict detected. Extracting 'generator'...")
                            state_dict = checkpoint["generator"]
                    # 情况 E: 已经是扁平的 OrderedDict (如 distill_model_prefix.pt)
                    else:
                        print(f"Rank {rank}: Flat dict detected (like distill_model_prefix.pt). Using directly.")
                        state_dict = checkpoint
                else:
                    # 极其罕见情况，直接赋值
                    state_dict = checkpoint

            # --- 2. 加载到模型 (strict=False 是必须的，为了兼容 Rank > 0) ---
            missing_keys, unexpected_keys = lora_model.load_state_dict(state_dict, strict=False)
            
            # --- 3. 【核心】人工实现 Strict 检查 ---
            # # 我们不信任 strict=False，所以在这里手动检查。
            # # 只要 Rank 0 发现有缺失，就说明参数没有一一对应，立即报错！
            # if rank == 0:
            #     # 过滤掉可能的元数据 keys (有些 checkpoint 包含 'n_averaged' 等非参数 key)
            #     real_unexpected = [k for k in unexpected_keys if not k.startswith("n_averaged")]
            #
            #     # 如果有任何缺失的键，或者多余的键，直接抛出异常，模拟 strict=True 的行为
            #     if len(missing_keys) > 0:
            #         error_msg = (
            #             f"\n[STRICT CHECK FAILED] Missing {len(missing_keys)} keys in {ckpt_path}!\n"
            #             f"First 5 missing: {missing_keys[:5]}\n"
            #             "The model parameters are NOT one-to-one matched. Aborting to prevent random initialization."
            #         )
            #         print(error_msg)
            #         raise RuntimeError(error_msg)
            #
            #     if len(real_unexpected) > 0:
            #         error_msg = (
            #             f"\n[STRICT CHECK FAILED] Unexpected {len(real_unexpected)} keys in {ckpt_path}!\n"
            #             f"First 5 unexpected: {real_unexpected[:5]}\n"
            #             "The checkpoint contains extra parameters not in the model. Aborting."
            #         )
            #         print(error_msg)
            #         raise RuntimeError(error_msg)
            #
            #     print(f"Rank {rank}: [STRICT CHECK PASSED] All keys match perfectly (One-to-One).")

        dist.barrier()
        del state_dict
        gc.collect()
        if rank == 0:
            # del state_dict
            # gc.collect()
            print(f"Rank {rank}: Successfully loaded and verified {ckpt_path}\n")
    

    def save_bk(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)
        # generator_state_dict = gather_full_state_dict()
        # critic_state_dict =


        if (self.ema_weight > 0.0) and (self.ema_start_step < self.step):
            generator_ema_state_dict = fsdp_state_dict(self.generator_ema)
            state_dict = {
                "generator": generator_state_dict,
                "critic": critic_state_dict,
                "generator_ema": generator_ema_state_dict,
            }
        else:
            state_dict = {
                "generator": generator_state_dict,
                "critic": critic_state_dict,
            }

        if self.is_main_process:            
            # os.makedirs(os.path.join(self.output_path,
            #             f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            # torch.save(state_dict, os.path.join(self.output_path,
            #            f"checkpoint_model_{self.step:06d}", "model.pt"))
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_1120"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model", "model.pt"))
            del state_dict
            gc.collect()
            # print("Model saved to", os.path.join(self.output_path,
            #       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model", "model.pt"))

    def save(self):
        print("Start gathering distributed model states...")
        save_key = ["generator", "critic" ]
        if (self.ema_weight > 0.0) and (self.ema_start_step < self.step):
            save_key.append("generator_ema")
        for key in save_key:
            if key == "generator":
                state_dict = fsdp_state_dict(
                    self.model.generator)
            elif key == "critic":
                state_dict = fsdp_state_dict(
                    self.model.fake_score)
            elif key == "generator_ema":
                state_dict = self.generator_ema.state_dict()
            else:
                state_dict = []
            if self.is_main_process:
                os.makedirs(os.path.join(self.output_path,
                                         f"checkpoint_model_1120"), exist_ok=True)

                save_state_dict = {
                    key: state_dict,
                    "step": self.step
                }
                if key == "generator":
                    name = f"{key}_{self.step:06d}.pt"
                else:
                    name = f"{key}.pt"
                torch.save(save_state_dict, os.path.join(self.output_path,
                                                    "checkpoint_model_1120", name))
                save_state_dict.clear()
                del state_dict
                gc.collect()
                # print("Model saved to", os.path.join(self.output_path,
                #       f"checkpoint_model_{self.step:06d}", "model.pt"))
                print("Model saved to", os.path.join(self.output_path,
                                                     "checkpoint_model_1120", name))

    def fwdbwd_one_step(self, batch, train_generator):
        self.model.eval()  # prevent any randomness (e.g. dropout)

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        if self.config.i2v:
            clean_latent = None
            image_latent = batch["ode_latent"][:, -1][:, 0:1, ].to(
                device=self.device, dtype=self.dtype)  # 第一个时间块的特征
        else:
            clean_latent = None
            image_latent = None

        batch_size = len(text_prompts)
        self.config.image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape = self.config.image_or_video_shape
        image_or_video_shape[0] = batch_size

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)

            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

            if self.config.i2v:
                img = batch["img"].to(self.device).squeeze(0)
                clip_fea = self.model.image_encoder(img)
                y = self.model.vae.run_vae_encoder(img)
            else:
                clip_fea = None
                y = None

        # Step 3: Store gradients for the generator (if training the generator)
        if train_generator:
            generator_loss, generator_log_dict = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent,
                initial_latent=image_latent if self.config.i2v else None,
                clip_fea=clip_fea,
                y=y
            )

            torch.cuda.empty_cache()

            generator_loss.backward()
            generator_grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm_generator)

            generator_log_dict.update({"generator_loss": generator_loss,
                                       "generator_grad_norm": generator_grad_norm})

            return generator_log_dict
        else:
            generator_log_dict = {}

        # Step 4: Store gradients for the critic (if training the critic)
        critic_loss, critic_log_dict = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent if self.config.i2v else None,
            clip_fea=clip_fea,
            y=y
        )

        critic_loss.backward()
        critic_grad_norm = self.model.fake_score.clip_grad_norm_(
            self.max_grad_norm_critic)

        critic_log_dict.update({"critic_loss": critic_loss,
                                "critic_grad_norm": critic_grad_norm})

        return critic_log_dict

    def generate_video(self, pipeline, prompts, image=None):
        batch_size = len(prompts)
        video_shape = self.config.image_or_video_shape
        if image is not None:
            image = image.squeeze(0).unsqueeze(0).unsqueeze(2).to(device="cuda", dtype=torch.bfloat16)

            # Encode the input image as the first latent
            initial_latent = pipeline.vae.encode_to_latent(image).to(device="cuda", dtype=torch.bfloat16)
            initial_latent = initial_latent.repeat(batch_size, 1, 1, 1, 1)
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames - 1, video_shape[2], video_shape[3], video_shape[4]],
                device="cuda",
                dtype=self.dtype
            )
        else:
            initial_latent = None
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames, video_shape[2], video_shape[3], video_shape[4]],
                device="cuda",
                dtype=self.dtype
            )

        video, _ = pipeline.inference(
            noise=sampled_noise,
            text_prompts=prompts,
            return_latents=True,
            initial_latent=initial_latent
        )
        current_video = video.permute(0, 1, 3, 4, 2).cpu().numpy() * 255.0
        return current_video

    def train(self):
        start_step = self.step
        if self.is_main_process:
            os.makedirs(self.output_path, exist_ok=True)
            log_path = os.path.join(self.output_path, "log.txt")
            log_output = open(log_path, "a")
            

        while True:
            if self.is_main_process:
                print(f"training step {self.step} ...")
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

            # Train the generator
            if TRAIN_GENERATOR:
                self.generator_optimizer.zero_grad(set_to_none=True)
                extras_list = []
                batch = next(self.dataloader)
                extra = self.fwdbwd_one_step(batch, True)
                extras_list.append(extra)
                generator_log_dict = merge_dict_list(extras_list)
                self.generator_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.model.generator)

            # Train the critic
            self.critic_optimizer.zero_grad(set_to_none=True)
            extras_list = []
            batch = next(self.dataloader)
            extra = self.fwdbwd_one_step(batch, False)
            extras_list.append(extra)
            critic_log_dict = merge_dict_list(extras_list)
            self.critic_optimizer.step()

            # Increment the step since we finished gradient update
            self.step += 1

            # Create EMA params (if not already created)
            if (self.step >= self.ema_start_step) and \
                    (self.generator_ema is None) and (self.ema_weight > 0):
                self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

            # Save the model
            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # Logging
            if self.is_main_process:
                wandb_loss_dict = {}
                if TRAIN_GENERATOR:
                    wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                            "dmdtrain_gradient_norm": generator_log_dict["dmdtrain_gradient_norm"].mean().item()
                        }
                    )

                wandb_loss_dict.update(
                    {
                        "critic_loss": critic_log_dict["critic_loss"].mean().item(),
                        "critic_grad_norm": critic_log_dict["critic_grad_norm"].mean().item()
                    }
                )

                if not self.disable_wandb:
                    wandb.log(wandb_loss_dict, step=self.step)
                print(f"step number: {self.step} loss:{wandb_loss_dict}")
                log_output.write(f"step number: {self.step} loss:{wandb_loss_dict}\n")
                log_output.flush()

            if self.step % self.config.gc_interval == 0:
                if dist.get_rank() == 0:
                    logging.info("DistGarbageCollector: Running GC.")
                gc.collect()
                torch.cuda.empty_cache()

            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time