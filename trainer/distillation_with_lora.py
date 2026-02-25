# import gc
# import logging

# from utils.dataset import ShardingLMDBDataset, cycle
# from utils.dataset import TextDataset, TextFolderDataset
# from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
# from utils.misc import (
#     set_seed,
#     merge_dict_list
# )
# import torch.distributed as dist
# from omegaconf import OmegaConf
# from model import CausVid, DMD, SiD
# import torch
# import wandb
# import time
# import os
# from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
# from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
# from torch.distributed.fsdp import MixedPrecision
# from dataclasses import asdict 

# # LoRA相关导入
# import peft
# from peft import get_peft_model_state_dict
# from torch.distributed.fsdp import (
#     FullyShardedDataParallel as FSDP,
#     StateDictType,
#     FullStateDictConfig,
#     FullOptimStateDictConfig, CPUOffload,
# )
# from torch.distributed.checkpoint.state_dict import get_state_dict, StateDictOptions

# class Trainer:
#     def __init__(self, config):
#         self.config = config
#         self.step = 0

#         # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
#         torch.backends.cuda.matmul.allow_tf32 = True
#         torch.backends.cudnn.allow_tf32 = True

#         launch_distributed_job()
#         global_rank = dist.get_rank()
#         self.world_size = dist.get_world_size()

#         self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
#         self.device = torch.cuda.current_device()
#         self.is_main_process = global_rank == 0
#         self.causal = config.causal
#         self.disable_wandb = config.disable_wandb

#         # use a random seed for the training
#         if config.seed == 0:
#             random_seed = torch.randint(0, 10000000, (1,), device=self.device)
#             dist.broadcast(random_seed, src=0)
#             config.seed = random_seed.item()

#         set_seed(config.seed + global_rank)

#         if self.is_main_process and not self.disable_wandb:
#             wandb.login(host=config.wandb_host, key=config.wandb_key)
#             wandb.init(
#                 config=OmegaConf.to_container(config, resolve=True),
#                 name=config.config_name,
#                 mode="online",
#                 entity=config.wandb_entity,
#                 project=config.wandb_project,
#                 dir=config.wandb_save_dir
#             )

#         self.output_path = config.logdir

#         # Step 2: Initialize the model and optimizer
#         if config.distribution_loss == "causvid":
#             self.model = CausVid(config, device=self.device)
#         elif config.distribution_loss == "dmd":
#             self.model = DMD(config, device=self.device)
#         elif config.distribution_loss == "sid":
#             self.model = SiD(config, device=self.device)
#         else:
#             raise ValueError("Invalid distribution matching loss")

#         # 确保基础模型权重使用正确的数据类型
#         model_dtype = torch.bfloat16 if config.mixed_precision else torch.float32
#         if self.is_main_process:
#             print(f"Setting base model dtype to: {model_dtype}")
        
#         # 转换基础模型权重到目标数据类型
#         print("aaaaaa")
#         # self.model.generator = self.model.generator.to(dtype=model_dtype)
#         # self.model.fake_score = self.model.fake_score.to(dtype=model_dtype)
#         # self.model.real_score = self.model.real_score.to(dtype=model_dtype)


#         def fsdp_auto_wrap_policy(module, recurse, nonwrapped_numel):
#             return size_based_auto_wrap_policy(
#                 module,
#                 recurse,
#                 nonwrapped_numel,
#                 min_num_params=int(1e8),  # 建议显式转为 int
#                 force_leaf_modules=[]
#             )
        
#         mp_policy = MixedPrecision(
#             param_dtype=model_dtype,
#             reduce_dtype=model_dtype,
#             buffer_dtype=model_dtype
#         )
        
#         # 包装 generator
#         self.model.generator = FSDP(
#             self.model.generator,
#             auto_wrap_policy=fsdp_auto_wrap_policy,
#             mixed_precision=mp_policy,          # 【关键修改】使用 mixed_precision 替代 dtype
#             device_id=torch.cuda.current_device(),
#             cpu_offload=CPUOffload(offload_params=False),
#             sync_module_states=True,
#             # auto_device_count=self.world_size # 注意：某些新版 PyTorch 可能也不需要这个参数，如果报错请删除这一行
#         )
#         torch.cuda.empty_cache()
#         gc.collect()


#         # 包装 fake_score
#         self.model.fake_score = FSDP(
#             self.model.fake_score,
#             auto_wrap_policy=fsdp_auto_wrap_policy,
#             mixed_precision=mp_policy,          # 【关键修改】
#             device_id=torch.cuda.current_device(),
#             cpu_offload=CPUOffload(offload_params=False),
#             sync_module_states=True,
#             # auto_device_count=self.world_size
#         )
#         torch.cuda.empty_cache()
#         gc.collect()


#         # 包装 real_score
#         self.model.real_score = FSDP(
#             self.model.real_score,
#             auto_wrap_policy=fsdp_auto_wrap_policy,
#             mixed_precision=mp_policy,          # 【关键修改】
#             device_id=torch.cuda.current_device(),
#             cpu_offload=CPUOffload(offload_params=False),
#             sync_module_states=True,
#             # auto_device_count=self.world_size
#         )
        
#         print("Cleaning up GPU memory before gathering state dict...")
#         torch.cuda.empty_cache()
#         gc.collect()
#         print("bbbbbb")
        
#         # Save pretrained model state_dicts to CPU
#         # self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()
#         self.fake_score_state_dict_cpu = {}
#         save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        
#         print("Gathering fake_score state_dict to CPU...")
        
#         # 再次尝试清理，确保万无一失
#         torch.cuda.empty_cache()
        
        
#         with FSDP.state_dict_type(self.model.fake_score, StateDictType.FULL_STATE_DICT, save_policy):
#             # 只有 Rank 0 会得到完整的字典，其他 rank 得到空字典或 None (取决于PyTorch版本行为)
#             self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()
            
#         if self.is_main_process:
#             print("Successfully gathered fake_score state_dict to CPU.")
        
#         # Auto resume configuration (needed for LoRA checkpoint loading)
#         auto_resume = getattr(config, "auto_resume", True)  # Default to True

#         # ================================= LoRA Configuration =================================
#         # 最重要的，把这个lora加上
#         print("cccccccc")
#         self.is_lora_enabled = False
#         self.lora_config = None
#         if hasattr(config, 'adapter') and config.adapter is not None:
#             print("dddddddd")

#             self.is_lora_enabled = True
#             self.lora_config = config.adapter
            
#             if self.is_main_process:
#                 print(f"LoRA enabled with config: {self.lora_config}")
#                 print("Loading base model and applying LoRA before FSDP wrapping...")
            
            
#             print("eeeeeeeeeeee")
#             # 1. Load base model first (config.generator_ckpt) - before applying LoRA and FSDP
#             base_checkpoint_path = getattr(config, "generator_ckpt", None)
#             if base_checkpoint_path:
#                 if self.is_main_process:
#                     print(f"Loading base model from {base_checkpoint_path} (before applying LoRA)")
#                 base_checkpoint = torch.load(base_checkpoint_path, map_location="cpu")
                
#                 # Load generator (directly; no key alignment needed since LoRA not applied yet)
#                 if "generator" in base_checkpoint:
#                     if self.is_main_process:
#                         print(f"Loading pretrained generator from {base_checkpoint_path}")
#                     result = self.model.generator.load_state_dict(base_checkpoint["generator"], strict=True)
#                     if self.is_main_process:
#                         print("Generator weights loaded successfully")
#                 elif "model" in base_checkpoint:
#                     if self.is_main_process:
#                         print(f"Loading pretrained generator from {base_checkpoint_path}")
#                     result = self.model.generator.load_state_dict(base_checkpoint["model"], strict=True)
#                     if self.is_main_process:
#                         print("Generator weights loaded successfully")
#                 else:
#                     if self.is_main_process:
#                         print("Warning: Generator checkpoint not found in base model.")
                
#                 # Load critic
#                 if "critic" in base_checkpoint:
#                     if self.is_main_process:
#                         print(f"Loading pretrained critic from {base_checkpoint_path}")
#                     result = self.model.fake_score.load_state_dict(base_checkpoint["critic"], strict=True)
#                     if self.is_main_process:
#                         print("Critic weights loaded successfully")
#                 else:
#                     if self.is_main_process:
#                         print("Warning: Critic checkpoint not found in base model.")

#                 # Load training step
#                 if "step" in base_checkpoint:
#                     self.step = base_checkpoint["step"]
#                     if self.is_main_process:
#                         print(f"base_checkpoint step: {self.step}")
#                 else:
#                     if self.is_main_process:
#                         print("Warning: Step not found in checkpoint, starting from step 0.")

#             else:
#                 if self.is_main_process:
#                     print("No history model to load")
#                     # raise ValueError("No base model checkpoint specified for LoRA training.")

#             # 2. Apply LoRA wrapping now (after loading base model, before FSDP wrapping)
#             if self.is_main_process:
#                 print("Applying LoRA to models...")
#             self.model.generator.model = self._configure_lora_for_model(self.model.generator.model, "generator")
            
#             # Configure LoRA for fake_score if needed
#             if getattr(self.lora_config, 'apply_to_critic', True):
#                 self.model.fake_score.model = self._configure_lora_for_model(self.model.fake_score.model, "fake_score")
#                 if self.is_main_process:
#                     print("LoRA applied to both generator and critic")
#             else:
#                 if self.is_main_process:
#                     print("LoRA applied to generator only")
            
#             # 3. Load LoRA weights before FSDP wrapping (if a checkpoint is available)
#             # lora_checkpoint_path = None
#             # if auto_resume and self.output_path:
#             #     # Find the latest checkpoint and verify it is a LoRA checkpoint
#             #     latest_checkpoint = self.find_latest_checkpoint(self.output_path)
#             #     if latest_checkpoint:
#             #         try:
#             #             checkpoint = torch.load(latest_checkpoint, map_location="cpu")
#             #             if "generator_lora" in checkpoint and "critic_lora" in checkpoint:
#             #                 lora_checkpoint_path = latest_checkpoint
#             #                 if self.is_main_process:
#             #                     print(f"Auto resume: Found LoRA checkpoint at {lora_checkpoint_path}")
#             #             else:
#             #                 raise ValueError(f"Checkpoint {latest_checkpoint} is not a LoRA checkpoint. "
#             #                                f"Found keys: {list(checkpoint.keys())}")
#             #         except Exception as e:
#             #             if self.is_main_process:
#             #                 print(f"Error validating checkpoint: {e}")
#             #             raise e
#             #     else:
#             #         if self.is_main_process:
#             #             print("Auto resume: No LoRA checkpoint found in logdir")
#             # elif auto_resume:
#             #     if self.is_main_process:
#             #         print("Auto resume enabled but no logdir specified for LoRA")
#             # else:
#             #     if self.is_main_process:
#             #         print("Auto resume disabled for LoRA")
            
#             # # If no auto-resumed LoRA checkpoint found, try config.lora_ckpt
#             # if lora_checkpoint_path is None:
#             #     lora_ckpt_path = getattr(config, "lora_ckpt", None)
#             #     if lora_ckpt_path:
#             #         try:
#             #             checkpoint = torch.load(lora_ckpt_path, map_location="cpu")
#             #             if "generator_lora" in checkpoint and "critic_lora" in checkpoint:
#             #                 lora_checkpoint_path = lora_ckpt_path
#             #                 if self.is_main_process:
#             #                     print(f"Using explicit LoRA checkpoint: {lora_checkpoint_path}")
#             #             else:
#             #                 raise ValueError(f"Explicit LoRA checkpoint {lora_ckpt_path} is not a valid LoRA checkpoint. "
#             #                                f"Found keys: {list(checkpoint.keys())}")
#             #         except Exception as e:
#             #             if self.is_main_process:
#             #                 print(f"Error loading explicit LoRA checkpoint: {e}")
#             #             raise e
#             #     else:
#             #         if self.is_main_process:
#             #             print("No LoRA checkpoint specified, starting LoRA training from scratch")
            
#             # # Load LoRA checkpoint (before FSDP wrapping)
#             # if lora_checkpoint_path:
#             #     if self.is_main_process:
#             #         print(f"Loading LoRA checkpoint from {lora_checkpoint_path} (before FSDP wrapping)")
#             #     lora_checkpoint = torch.load(lora_checkpoint_path, map_location="cpu")
                
#             #     # Load LoRA weights using PEFT's standard method
#             #     if "generator_lora" in lora_checkpoint:
#             #         if self.is_main_process:
#             #             print(f"Loading LoRA generator weights: {len(lora_checkpoint['generator_lora'])} keys in checkpoint")
                    
#             #         # Use PEFT's set_peft_model_state_dict; it automatically aligns key names
#             #         peft.set_peft_model_state_dict(self.model.generator.model, lora_checkpoint["generator_lora"])
                
#             #     if "critic_lora" in lora_checkpoint:
#             #         if self.is_main_process:
#             #             print(f"Loading LoRA critic weights: {len(lora_checkpoint['critic_lora'])} keys in checkpoint")
                    
#             #         # Use PEFT's set_peft_model_state_dict; it automatically aligns key names
#             #         peft.set_peft_model_state_dict(self.model.fake_score.model, lora_checkpoint["critic_lora"])

#             #     # Load training step
#             #     if "step" in lora_checkpoint:
#             #         self.step = lora_checkpoint["step"]
#             #         if self.is_main_process:
#             #             print(f"Resuming LoRA training from step {self.step}")
#             # else:
#             #     if self.is_main_process:
#             #         print("No LoRA checkpoint to load, starting from scratch")


#         # 3. Load LoRA weights before FSDP wrapping (Revised logic)
#             lora_ckpt_path = None
            
#             # Priority 1: Auto resume
#             if auto_resume and self.output_path:
#                 latest_checkpoint = self.find_latest_checkpoint(self.output_path)
#                 if latest_checkpoint:
#                     if self.is_main_process:
#                         print(f"Auto resume: Found checkpoint at {latest_checkpoint}")
#                     lora_ckpt_path = latest_checkpoint
#                 else:
#                     if self.is_main_process:
#                         print("Auto resume: No checkpoint found in logdir")

#             # Priority 2: Config explicit path (if no auto resume)
#             if lora_ckpt_path is None:
#                 config_lora_path = getattr(config, "lora_ckpt", None)
#                 if config_lora_path:
#                     # Check if file exists to avoid crashing
#                     if os.path.exists(config_lora_path):
#                         lora_ckpt_path = config_lora_path
#                         if self.is_main_process:
#                             print(f"Using explicit LoRA checkpoint: {lora_ckpt_path}")
#                     else:
#                         if self.is_main_process:
#                             print(f"WARNING: Explicit LoRA checkpoint not found at {config_lora_path}. Starting from scratch.")

#             # Actual Loading Logic with Key Conversion
#             if lora_ckpt_path:
#                 if self.is_main_process:
#                     print(f"Processing LoRA checkpoint: {lora_ckpt_path}")
                
#                 try:
#                     # Load the file
#                     checkpoint = torch.load(lora_ckpt_path, map_location="cpu")
                    
#                     # Container for extracted weights
#                     generator_lora_state = None
#                     critic_lora_state = None
                    
#                     # Case A: Your internal format (saved by this trainer)
#                     # Checkpoint structure: {'generator_lora': {...}, 'critic_lora': {...}, 'step': ...}
#                     if "generator_lora" in checkpoint:
#                         if self.is_main_process:
#                             print("Detected internal trainer format (generator_lora key found).")
#                         generator_lora_state = checkpoint["generator_lora"]
#                         if "critic_lora" in checkpoint:
#                             critic_lora_state = checkpoint["critic_lora"]
#                         if "step" in checkpoint:
#                             self.step = checkpoint["step"]
#                             if self.is_main_process:
#                                 print(f"Resuming step: {self.step}")

#                     # Case B: External/Diffusers format (raw dictionary)
#                     # Checkpoint structure: {'diffusion_model.blocks...': ...}
#                     else:
#                         if self.is_main_process:
#                             print("Detected raw/external format. Converting keys for PEFT compatibility...")
                        
#                         # Define Key Conversion Function
#                         def convert_keys_to_peft(state_dict):
#                             new_dict = {}
#                             for k, v in state_dict.items():
#                                 # 1. Handle Prefix: diffusion_model -> base_model.model
#                                 if k.startswith("diffusion_model."):
#                                     new_k = k.replace("diffusion_model.", "base_model.model.")
#                                 elif not k.startswith("base_model.model."):
#                                     # If no prefix, prepend standard PEFT prefix
#                                     new_k = f"base_model.model.{k}"
#                                 else:
#                                     new_k = k
                                
#                                 # 2. Handle Layer Names: lora_down/up -> lora_A/B
#                                 new_k = new_k.replace(".lora_down.", ".lora_A.")
#                                 new_k = new_k.replace(".lora_up.", ".lora_B.")
                                
#                                 # 3. Filter out incompatible keys (like diff_b used in some implementations)
#                                 if "diff_b" in k or "diff" in k:
#                                     # Optional: You can keep them if your PEFT config expects them, 
#                                     # but standard LoRA usually works with A/B weights.
#                                     # Uncomment next line to skip them if they cause errors
#                                     # continue 
#                                     pass

#                                 new_dict[new_k] = v
#                             return new_dict

#                         converted_state = convert_keys_to_peft(checkpoint)
                        
#                         # Assign same weights to both (since external checkpoint usually just holds the diffusion model)
#                         generator_lora_state = converted_state
#                         # If applying to critic, use the same weights initially
#                         critic_lora_state = converted_state 

#                     # Load into Generator
#                     if generator_lora_state:
#                         # set_peft_model_state_dict handles the loading safely
#                         missing, unexpected = peft.set_peft_model_state_dict(self.model.generator.model, generator_lora_state)
#                         if self.is_main_process:
#                             print(f"Generator LoRA loaded. Missing: {len(missing)}, Unexpected: {len(unexpected)}")

#                     # Load into Critic
#                     if critic_lora_state and getattr(self.lora_config, 'apply_to_critic', True):
#                         missing, unexpected = peft.set_peft_model_state_dict(self.model.fake_score.model, critic_lora_state)
#                         if self.is_main_process:
#                             print(f"Critic LoRA loaded. Missing: {len(missing)}, Unexpected: {len(unexpected)}")

#                 except Exception as e:
#                     if self.is_main_process:
#                         print(f"ERROR: Failed to load LoRA checkpoint: {e}")
#                         print("Continuing with random LoRA initialization to avoid crash...")
#                     # Do NOT raise e, allow training to continue
#             else:
#                 if self.is_main_process:
#                     print("No LoRA checkpoint to load, starting from scratch")
                    
#         # FSDP包装（在LoRA应用之后）
#         if self.is_main_process:
#             print("Wrapping models with FSDP...")
        
#         self.model.generator = fsdp_wrap(
#             self.model.generator,
#             sharding_strategy=config.sharding_strategy,
#             mixed_precision=config.mixed_precision,
#             wrap_strategy=config.generator_fsdp_wrap_strategy,
#             cpu_offload=False
#         )

#         self.model.real_score = fsdp_wrap(
#             self.model.real_score,
#             sharding_strategy=config.sharding_strategy,
#             mixed_precision=config.mixed_precision,
#             wrap_strategy=config.real_score_fsdp_wrap_strategy,
#             cpu_offload=False
#         )
        
#         # 修复CPU offload配置：使用rank0_only=True避免CPU内存溢出
#         self.model.fake_score = fsdp_wrap(
#             self.model.fake_score,
#             sharding_strategy=config.sharding_strategy,
#             mixed_precision=config.mixed_precision,
#             wrap_strategy=config.fake_score_fsdp_wrap_strategy,
#             cpu_offload=True
#         )

#         self.model.text_encoder = fsdp_wrap(
#             self.model.text_encoder,
#             sharding_strategy=config.sharding_strategy,
#             mixed_precision=config.mixed_precision,
#             wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
#             cpu_offload=getattr(config, "text_encoder_cpu_offload", True)
#         )

#         if self.config.i2v:
#             self.model.image_encoder = fsdp_wrap(
#                 self.model.image_encoder,
#                 sharding_strategy=config.sharding_strategy,
#                 mixed_precision=config.mixed_precision,
#                 wrap_strategy=config.image_encoder_fsdp_wrap_strategy,
#                 min_num_params=int(5e6),
#                 cpu_offload=getattr(config, "image_encoder_cpu_offload", True)
#             )
#             self.model.vae = self.model.vae.to(
#                 device=self.device, dtype=torch.bfloat16)

#         elif not config.no_visualize or config.load_raw_video:
#             self.model.vae = self.model.vae.to(
#                 device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

#         self.generator_optimizer = torch.optim.AdamW(
#             [param for param in self.model.generator.parameters()
#              if param.requires_grad],
#             lr=config.lr,
#             betas=(config.beta1, config.beta2),
#             weight_decay=config.weight_decay
#         )

#         self.critic_optimizer = torch.optim.AdamW(
#             [param for param in self.model.fake_score.parameters()
#              if param.requires_grad],
#             lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
#             betas=(config.beta1_critic, config.beta2_critic),
#             weight_decay=config.weight_decay
#         )

#         # Step 3: Initialize the dataloader
#         if self.config.i2v:
#             dataset = ShardingLMDBDataset(config.data_path, max_pair=int(1e8))
#         else:
#             if self.config.data_type == "text_folder":
#                 dataset = TextFolderDataset(config.data_path)
#             elif self.config.data_type == "text_file":
#                 dataset = TextDataset(config.data_path)
#             else:
#                 raise ValueError("Invalid data type")
            
#         sampler = torch.utils.data.distributed.DistributedSampler(
#             dataset, shuffle=True, drop_last=True)
#         dataloader = torch.utils.data.DataLoader(
#             dataset,
#             batch_size=config.batch_size,
#             sampler=sampler,
#             num_workers=8)

#         if dist.get_rank() == 0:
#             print("DATASET SIZE %d" % len(dataset))
#         self.dataloader = cycle(dataloader)

#         ##############################################################################################################
#         # 6. Set up EMA parameter containers
#         rename_param = (
#             lambda name: name.replace("_fsdp_wrapped_module.", "")
#             .replace("_checkpoint_wrapped_module.", "")
#             .replace("_orig_mod.", "")
#         )
#         self.name_to_trainable_params = {}
#         for n, p in self.model.generator.named_parameters():
#             if not p.requires_grad:
#                 continue

#             renamed_n = rename_param(n)
#             self.name_to_trainable_params[renamed_n] = p
#         self.ema_weight = config.get("ema_weight", -1.0)
#         self.ema_start_step = config.get("ema_start_step", 0)
#         self.generator_ema = None
#         if (self.ema_weight > 0.0) and (self.step >= self.ema_start_step):
#             print(f"Setting up EMA with weight {self.ema_weight}")
#             self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

#         ##############################################################################################################
#         # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
#         if getattr(config, "generator_ckpt", False):
#             print(f"Loading pretrained generator from {config.generator_ckpt}")
#             state_dict = torch.load(config.generator_ckpt, map_location="cpu")
#             if "generator" in state_dict:
#                 state_dict = state_dict["generator"]
#             elif "model" in state_dict:
#                 state_dict = state_dict["model"]
#             self.model.generator.load_state_dict(
#                 state_dict, strict=True
#             )

#         ##############################################################################################################

#         # Let's delete EMA params for early steps to save some computes at training and inference
#         # if self.step < config.ema_start_step:
#         #     self.generator_ema = None

#         self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
#         self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
#         self.previous_time = None

#     def save(self):
#         print("Start gathering distributed model states...")
        
#         if self.is_lora_enabled:
#             # LoRA模式：只保存LoRA权重
#             generator_lora_state_dict = self._gather_lora_state_dict(self.model.generator.model)
#             critic_lora_state_dict = self._gather_lora_state_dict(self.model.generator.model)
            
#             state_dict = {
#                 "generator_lora": generator_lora_state_dict,
#                 "critic_lora": critic_lora_state_dict,
#                 "step": self.step,
#             }
            
#             if self.is_main_process:
#                 print(f"Saving LoRA weights at step {self.step}")
#         else:
#             # 标准模式：保存完整模型权重
#             generator_state_dict = fsdp_state_dict(
#                 self.model.generator)
#             critic_state_dict = fsdp_state_dict(
#                 self.model.fake_score)

#             if (self.ema_weight > 0.0) and (self.ema_start_step < self.step):
#                 state_dict = {
#                     "generator": generator_state_dict,
#                     "critic": critic_state_dict,
#                     "generator_ema": self.generator_ema.state_dict(),
#                 }
#             else:
#                 state_dict = {
#                     "generator": generator_state_dict,
#                     "critic": critic_state_dict,
#                 }

#         if self.is_main_process:
#             os.makedirs(os.path.join(self.output_path,
#                         f"checkpoint_model_{self.step:06d}"), exist_ok=True)
#             torch.save(state_dict, os.path.join(self.output_path,
#                        f"checkpoint_model_{self.step:06d}", "model.pt"))
#             print("Model saved to", os.path.join(self.output_path,
#                   f"checkpoint_model_{self.step:06d}", "model.pt"))

#     def fwdbwd_one_step(self, batch, train_generator):
#         self.model.eval()  # prevent any randomness (e.g. dropout)

#         if self.step % 20 == 0:
#             torch.cuda.empty_cache()

#         # Step 1: Get the next batch of text prompts
#         text_prompts = batch["prompts"]
#         if self.config.i2v:
#             clean_latent = None
#             image_latent = batch["ode_latent"][:, -1][:, 0:1, ].to(
#                 device=self.device, dtype=self.dtype)  # 第一个时间块的特征
#         else:
#             clean_latent = None
#             image_latent = None

#         batch_size = len(text_prompts)
#         image_or_video_shape = list(self.config.image_or_video_shape)
#         image_or_video_shape[0] = batch_size

#         # Step 2: Extract the conditional infos
#         with torch.no_grad():
#             conditional_dict = self.model.text_encoder(
#                 text_prompts=text_prompts)

#             if not getattr(self, "unconditional_dict", None):
#                 unconditional_dict = self.model.text_encoder(
#                     text_prompts=[self.config.negative_prompt] * batch_size)
#                 unconditional_dict = {k: v.detach()
#                                       for k, v in unconditional_dict.items()}
#                 self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
#             else:
#                 unconditional_dict = self.unconditional_dict

#             if self.config.i2v:
#                 img = batch["img"].to(self.device).squeeze(0)
#                 clip_fea = self.model.image_encoder(img)
#                 y = self.model.vae.run_vae_encoder(img)
#             else:
#                 clip_fea = None
#                 y = None

#         # Step 3: Store gradients for the generator (if training the generator)
#         if train_generator:
#             generator_loss, generator_log_dict = self.model.generator_loss(
#                 image_or_video_shape=image_or_video_shape,
#                 conditional_dict=conditional_dict,
#                 unconditional_dict=unconditional_dict,
#                 clean_latent=clean_latent,
#                 initial_latent=image_latent if self.config.i2v else None,
#                 clip_fea=clip_fea,
#                 y=y
#             )

#             torch.cuda.empty_cache()

#             generator_loss.backward()
#             generator_grad_norm = self.model.generator.clip_grad_norm_(
#                 self.max_grad_norm_generator)

#             generator_log_dict.update({"generator_loss": generator_loss,
#                                        "generator_grad_norm": generator_grad_norm})

#             return generator_log_dict
#         else:
#             generator_log_dict = {}

#         # Step 4: Store gradients for the critic (if training the critic)
#         critic_loss, critic_log_dict = self.model.critic_loss(
#             image_or_video_shape=image_or_video_shape,
#             conditional_dict=conditional_dict,
#             unconditional_dict=unconditional_dict,
#             clean_latent=clean_latent,
#             initial_latent=image_latent if self.config.i2v else None,
#             clip_fea=clip_fea,
#             y=y
#         )

#         critic_loss.backward()
#         critic_grad_norm = self.model.fake_score.clip_grad_norm_(
#             self.max_grad_norm_critic)

#         critic_log_dict.update({"critic_loss": critic_loss,
#                                 "critic_grad_norm": critic_grad_norm})

#         return critic_log_dict

#     def generate_video(self, pipeline, prompts, image=None):
#         batch_size = len(prompts)
#         if image is not None:
#             image = image.squeeze(0).unsqueeze(0).unsqueeze(2).to(device="cuda", dtype=torch.bfloat16)

#             # Encode the input image as the first latent
#             initial_latent = pipeline.vae.encode_to_latent(image).to(device="cuda", dtype=torch.bfloat16)
#             initial_latent = initial_latent.repeat(batch_size, 1, 1, 1, 1)
#             sampled_noise = torch.randn(
#                 [batch_size, self.model.num_training_frames - 1, 16, 60, 104],
#                 device="cuda",
#                 dtype=self.dtype
#             )
#         else:
#             initial_latent = None
#             sampled_noise = torch.randn(
#                 [batch_size, self.model.num_training_frames, 16, 60, 104],
#                 device="cuda",
#                 dtype=self.dtype
#             )

#         video, _ = pipeline.inference(
#             noise=sampled_noise,
#             text_prompts=prompts,
#             return_latents=True,
#             initial_latent=initial_latent
#         )
#         current_video = video.permute(0, 1, 3, 4, 2).cpu().numpy() * 255.0
#         return current_video

#     def train(self):
#         start_step = self.step

#         while True:
#             if self.is_main_process:
#                 print(f"training step {self.step} ...")
#             TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

#             # Train the generator
#             if TRAIN_GENERATOR:
#                 self.generator_optimizer.zero_grad(set_to_none=True)
#                 extras_list = []
#                 batch = next(self.dataloader)
#                 extra = self.fwdbwd_one_step(batch, True)
#                 extras_list.append(extra)
#                 generator_log_dict = merge_dict_list(extras_list)
#                 self.generator_optimizer.step()
#                 if self.generator_ema is not None:
#                     self.generator_ema.update(self.model.generator)

#             # Train the critic
#             self.critic_optimizer.zero_grad(set_to_none=True)
#             extras_list = []
#             batch = next(self.dataloader)
#             extra = self.fwdbwd_one_step(batch, False)
#             extras_list.append(extra)
#             critic_log_dict = merge_dict_list(extras_list)
#             self.critic_optimizer.step()

#             # Increment the step since we finished gradient update
#             self.step += 1

#             # Create EMA params (if not already created)
#             if (self.step >= self.ema_start_step) and \
#                     (self.generator_ema is None) and (self.ema_weight > 0):
#                 self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

#             # Save the model
#             if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
#                 torch.cuda.empty_cache()
#                 self.save()
#                 torch.cuda.empty_cache()

#             # Logging
#             if self.is_main_process:
#                 wandb_loss_dict = {}
#                 if TRAIN_GENERATOR:
#                     wandb_loss_dict.update(
#                         {
#                             "generator_loss": generator_log_dict["generator_loss"].mean().item(),
#                             "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
#                             "dmdtrain_gradient_norm": generator_log_dict["dmdtrain_gradient_norm"].mean().item()
#                         }
#                     )

#                 wandb_loss_dict.update(
#                     {
#                         "critic_loss": critic_log_dict["critic_loss"].mean().item(),
#                         "critic_grad_norm": critic_log_dict["critic_grad_norm"].mean().item()
#                     }
#                 )

#                 if not self.disable_wandb:
#                     wandb.log(wandb_loss_dict, step=self.step)

#             if self.step % self.config.gc_interval == 0:
#                 if dist.get_rank() == 0:
#                     logging.info("DistGarbageCollector: Running GC.")
#                 gc.collect()
#                 torch.cuda.empty_cache()

#             if self.is_main_process:
#                 current_time = time.time()
#                 if self.previous_time is None:
#                     self.previous_time = current_time
#                 else:
#                     if not self.disable_wandb:
#                         wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
#                     self.previous_time = current_time
#     def _configure_lora_for_model(self, transformer, model_name):
#         """Configure LoRA for a WanDiffusionWrapper model"""
#         # Find all Linear modules in WanAttentionBlock modules
#         target_linear_modules = set()
        
#         # Define the specific modules we want to apply LoRA to
#         if model_name == 'generator':
#             adapter_target_modules = ['WanAttentionBlock']
#         elif model_name == 'fake_score':
#             adapter_target_modules = ['WanAttentionBlock']
#         else:
#             raise ValueError(f"Invalid model name: {model_name}")
        
#         for name, module in transformer.named_modules():
#             if module.__class__.__name__ in adapter_target_modules:
#                 for full_submodule_name, submodule in module.named_modules(prefix=name):
#                     if isinstance(submodule, torch.nn.Linear):
#                         target_linear_modules.add(full_submodule_name)
        
#         target_linear_modules = list(target_linear_modules)
        
#         if self.is_main_process:
#             print(f"LoRA target modules for {model_name}: {len(target_linear_modules)} Linear layers")
#             if getattr(self.lora_config, 'verbose', False):
#                 for module_name in sorted(target_linear_modules):
#                     print(f"  - {module_name}")
        
#         # Create LoRA config
#         adapter_type = self.lora_config.get('type', 'lora')
#         if adapter_type == 'lora':
#             peft_config = peft.LoraConfig(
#                 r=self.lora_config.get('rank', 16),
#                 lora_alpha=self.lora_config.get('alpha', None) or self.lora_config.get('rank', 16),
#                 lora_dropout=self.lora_config.get('dropout', 0.0),
#                 target_modules=target_linear_modules,
#                 # task_type="FEATURE_EXTRACTION"        # Remove this; not needed for diffusion models
#             )
#         else:
#             raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')
        
#         # Apply LoRA to the transformer
#         lora_model = peft.get_peft_model(transformer, peft_config)
#         # lora_model = peft.get_peft_model(transformer, peft_config, autocast_adapter_dtype=False) # 用bf16经典会有损。

#         # 确保LoRA权重与基础模型数据类型一致
#         if self.config.mixed_precision:
#             # 当启用混合精度时，将LoRA参数转换为bfloat16
#             for name, param in lora_model.named_parameters():
#                 if 'lora' in name or param.requires_grad:
#                     param.data = param.data.to(torch.bfloat16)
            
#             if self.is_main_process:
#                 print(f"LoRA parameters converted to bfloat16 for mixed precision training")

#         # if self.is_main_process:
#         #     print('peft_config', peft_config)
#         #     lora_model.print_trainable_parameters()
#         #
#         #     # 调试信息：检查数据类型
#         #     print(f"Base model dtype: {transformer.dtype}")
#         #     lora_param_types = {}
#         #     for name, param in lora_model.named_parameters():
#         #         if 'lora' in name:
#         #             lora_param_types[name] = param.dtype
#         #     print(f"LoRA parameter dtypes: {lora_param_types}")

#         return lora_model
    
#     def _gather_lora_state_dict(self, lora_model):
#         "On rank-0, gather FULL_STATE_DICT, then filter only LoRA weights"
#         # with FSDP.state_dict_type(
#         #     lora_model,                       # lora_model contains nested FSDP submodules
#         #     StateDictType.FULL_STATE_DICT,
#         #     FullStateDictConfig(rank0_only=True, offload_to_cpu=True)
#         # ):
#         #     full = lora_model.state_dict()

#         opts = StateDictOptions(
#             full_state_dict=True,
#             cpu_offload=True,
#             broadcast_from_rank0=True,  # 这样只有 rank 0 会有完整 state_dict
#         )

#         # 注意 第二个参数传 None，因为没有 optimizer
#         full, _ = get_state_dict(lora_model, [], options=opts)

#         # full 是一个 dict（state_dict），rank 0 拿到完整 copy，其它 rank 可能是空
        
#         return get_peft_model_state_dict(lora_model, state_dict=full)

    
#     def find_latest_checkpoint(self, logdir):
#         """Find the latest checkpoint in the logdir."""
#         if not os.path.exists(logdir):
#             return None
        
#         checkpoint_dirs = []
#         for item in os.listdir(logdir):
#             if item.startswith("checkpoint_model_") and os.path.isdir(os.path.join(logdir, item)):
#                 try:
#                     # Extract step number from directory name
#                     step_str = item.replace("checkpoint_model_", "")
#                     step = int(step_str)
#                     checkpoint_path = os.path.join(logdir, item, "model.pt")
#                     if os.path.exists(checkpoint_path):
#                         checkpoint_dirs.append((step, checkpoint_path))
#                 except ValueError:
#                     continue
        
#         if not checkpoint_dirs:
#             return None
        
#         # Sort by step number and return the latest one
#         checkpoint_dirs.sort(key=lambda x: x[0])
#         latest_step, latest_path = checkpoint_dirs[-1]
#         return latest_path


import gc
import logging
import os
import time
import torch
import torch.distributed as dist
import wandb
from omegaconf import OmegaConf
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, CPUOffload, StateDictType, FullStateDictConfig
from torch.distributed.checkpoint.state_dict import get_state_dict, StateDictOptions

# LoRA相关导入
import peft
from peft import get_peft_model_state_dict

from model import CausVid, DMD, SiD
from utils.dataset import ShardingLMDBDataset, cycle, TextDataset, TextFolderDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed, merge_dict_list

class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment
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

        # Step 2: Initialize the model
        if config.distribution_loss == "causvid":
            self.model = CausVid(config, device=self.device)
        elif config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device)
        elif config.distribution_loss == "sid":
            self.model = SiD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")

        model_dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        if self.is_main_process:
            print(f"Setting base model dtype to: {model_dtype}")
        
        # --- 【修改点1：删除此处原有的手动 FSDP 包装代码】 ---
        # 原代码在这里进行了 FSDP 包装，这是错误的，因为 LoRA 还没加载。
        # 我们只需要清理一下显存即可。
        torch.cuda.empty_cache()
        gc.collect()

        # --- 【修改点2：直接备份 fake_score 到 CPU】 ---
        # 此时模型还在 GPU 上且未被切片，直接把 state_dict 转到 CPU 即可
        print("Gathering fake_score state_dict to CPU...")
        self.fake_score_state_dict_cpu = {
            k: v.cpu() for k, v in self.model.fake_score.state_dict().items()
        }
        
        if self.is_main_process:
            print("Successfully gathered fake_score state_dict to CPU.")
        
        # Auto resume configuration
        auto_resume = getattr(config, "auto_resume", True)

        # ================================= LoRA Configuration =================================
        self.is_lora_enabled = False
        self.lora_config = None
        
        # Load Base Model First (Before LoRA or FSDP)
        base_checkpoint_path = getattr(config, "generator_ckpt", None)
        if base_checkpoint_path:
            if self.is_main_process:
                print(f"Loading base model from {base_checkpoint_path}")
            
            # Load to CPU first to avoid OOM
            base_checkpoint = torch.load(base_checkpoint_path, map_location="cpu")
            
            # Load generator
            if "generator" in base_checkpoint:
                self.model.generator.load_state_dict(base_checkpoint["generator"], strict=True)
            elif "model" in base_checkpoint:
                self.model.generator.load_state_dict(base_checkpoint["model"], strict=True)
            else:
                if self.is_main_process:
                    print("Warning: Generator checkpoint not found in base model.")
            
            # Load critic
            if "critic" in base_checkpoint:
                self.model.fake_score.load_state_dict(base_checkpoint["critic"], strict=True)
            
            if "step" in base_checkpoint:
                self.step = base_checkpoint["step"]
                if self.is_main_process:
                    print(f"base_checkpoint step: {self.step}")
            
            if self.is_main_process:
                print("Base model weights loaded successfully")
            
            # Clean up
            del base_checkpoint
            torch.cuda.empty_cache()

        # Apply LoRA
        if hasattr(config, 'adapter') and config.adapter is not None:
            self.is_lora_enabled = True
            self.lora_config = config.adapter
            
            if self.is_main_process:
                print(f"LoRA enabled with config: {self.lora_config}")
                print("Applying LoRA to models...")
            
            # Apply LoRA to Generator
            self.model.generator.model = self._configure_lora_for_model(self.model.generator.model, "generator")
            
            # Apply LoRA to Critic (if configured)
            if getattr(self.lora_config, 'apply_to_critic', True):
                self.model.fake_score.model = self._configure_lora_for_model(self.model.fake_score.model, "fake_score")
                if self.is_main_process:
                    print("LoRA applied to both generator and critic")
            
            # Load LoRA Weights (if resuming)
            lora_ckpt_path = None
            # Priority 1: Auto resume from logdir
            if auto_resume and self.output_path:
                latest_checkpoint = self.find_latest_checkpoint(self.output_path)
                if latest_checkpoint:
                    lora_ckpt_path = latest_checkpoint
                    if self.is_main_process:
                        print(f"Auto resume: Found checkpoint at {lora_ckpt_path}")

            # Priority 2: Explicit config
            if lora_ckpt_path is None:
                config_lora_path = getattr(config, "lora_ckpt", None)
                if config_lora_path and os.path.exists(config_lora_path):
                    lora_ckpt_path = config_lora_path
                    if self.is_main_process:
                        print(f"Using explicit LoRA checkpoint: {lora_ckpt_path}")

            if lora_ckpt_path:
                if self.is_main_process:
                    print(f"Processing LoRA checkpoint: {lora_ckpt_path}")
                try:
                    checkpoint = torch.load(lora_ckpt_path, map_location="cpu")
                    
                    generator_lora_state = None
                    critic_lora_state = None
                    
                    # Case A: Internal format
                    if "generator_lora" in checkpoint:
                        generator_lora_state = checkpoint["generator_lora"]
                        critic_lora_state = checkpoint.get("critic_lora")
                        if "step" in checkpoint:
                            self.step = checkpoint["step"]
                    # Case B: External format
                    else:
                        if self.is_main_process:
                            print("Detected raw/external format. Converting keys...")
                        # Simple conversion helper
                        new_dict = {}
                        for k, v in checkpoint.items():
                            new_k = k
                            if k.startswith("diffusion_model."):
                                new_k = k.replace("diffusion_model.", "base_model.model.")
                            elif not k.startswith("base_model.model."):
                                new_k = f"base_model.model.{k}"
                            new_k = new_k.replace(".lora_down.", ".lora_A.").replace(".lora_up.", ".lora_B.")
                            new_dict[new_k] = v
                        generator_lora_state = new_dict
                        critic_lora_state = new_dict

                    # Load weights
                    if generator_lora_state:
                        peft.set_peft_model_state_dict(self.model.generator.model, generator_lora_state)
                    if critic_lora_state and getattr(self.lora_config, 'apply_to_critic', True):
                        peft.set_peft_model_state_dict(self.model.fake_score.model, critic_lora_state)
                        
                    if self.is_main_process:
                        print("LoRA weights loaded successfully")
                        
                except Exception as e:
                    if self.is_main_process:
                        print(f"ERROR: Failed to load LoRA checkpoint: {e}. Starting from scratch/base.")
            else:
                if self.is_main_process:
                    print("No LoRA checkpoint to load, starting LoRA training from scratch")

        # --- 【修改点3：FSDP 包装 (添加默认策略)】 ---
        if self.is_main_process:
            print("Wrapping models with FSDP...")
        
        # 设置一个默认策略，防止 config 中没有配置导致 None
        default_strategy = 'size_based' 

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            # Fix: ensure wrap_strategy is not None
            wrap_strategy=getattr(config, "generator_fsdp_wrap_strategy", None) or default_strategy,
            cpu_offload=False
        )

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            # Fix: ensure wrap_strategy is not None
            wrap_strategy=getattr(config, "real_score_fsdp_wrap_strategy", None) or default_strategy,
            cpu_offload=False
        )
        
        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            # Fix: ensure wrap_strategy is not None
            wrap_strategy=getattr(config, "fake_score_fsdp_wrap_strategy", None) or default_strategy,
            cpu_offload=True
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            # Fix: ensure wrap_strategy is not None
            wrap_strategy=getattr(config, "text_encoder_fsdp_wrap_strategy", None) or default_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", True)
        )

        if self.config.i2v:
            self.model.image_encoder = fsdp_wrap(
                self.model.image_encoder,
                sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision,
                wrap_strategy=getattr(config, "image_encoder_fsdp_wrap_strategy", None) or default_strategy,
                min_num_params=int(5e6),
                cpu_offload=getattr(config, "image_encoder_cpu_offload", True)
            )
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16)

        elif not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        # Optimizers
        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters() if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters() if param.requires_grad],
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
            num_workers=8)

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        # Set up EMA
        self.name_to_trainable_params = {}
        # Helper to rename params for EMA mapping (simplified)
        def rename_param(name):
             return name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "").replace("_orig_mod.", "")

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

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None

    # def save(self):
    #     print("Start gathering distributed model states...")
    #
    #     if self.is_lora_enabled:
    #         # LoRA模式：只保存LoRA权重
    #         generator_lora_state_dict = self._gather_lora_state_dict(self.model.generator.model)
    #         critic_lora_state_dict = self._gather_lora_state_dict(self.model.fake_score.model) # Fix: use fake_score model
    #
    #         state_dict = {
    #             "generator_lora": generator_lora_state_dict,
    #             "critic_lora": critic_lora_state_dict,
    #             "step": self.step,
    #         }
    #
    #         if self.is_main_process:
    #             print(f"Saving LoRA weights at step {self.step}")
    #     else:
    #         # 标准模式：保存完整模型权重
    #         generator_state_dict = fsdp_state_dict(self.model.generator)
    #         critic_state_dict = fsdp_state_dict(self.model.fake_score)
    #
    #         if (self.ema_weight > 0.0) and (self.ema_start_step < self.step):
    #             state_dict = {
    #                 "generator": generator_state_dict,
    #                 "critic": critic_state_dict,
    #                 "generator_ema": self.generator_ema.state_dict(),
    #             }
    #         else:
    #             state_dict = {
    #                 "generator": generator_state_dict,
    #                 "critic": critic_state_dict,
    #             }
    #
    #     if self.is_main_process:
    #         save_dir = os.path.join(self.output_path, f"checkpoint_model_{self.step:06d}")
    #         os.makedirs(save_dir, exist_ok=True)
    #         torch.save(state_dict, os.path.join(save_dir, "model.pt"))
    #         print("Model saved to", os.path.join(save_dir, "model.pt"))


    def save(self):
        print("Start gathering distributed model states...")
        save_key = ["generator", "critic" ]
        if (self.ema_weight > 0.0) and (self.ema_start_step < self.step):
            save_key.append("generator_ema")
        for key in save_key:
            if key == "generator":
                state_dict = self._gather_lora_state_dict(
                    self.model.generator)
            elif key == "critic":
                state_dict = self._gather_lora_state_dict(
                    self.model.fake_score)
            elif key == "generator_ema":
                state_dict = self.generator_ema.state_dict()
            else:
                state_dict = []
            if self.is_main_process:
                os.makedirs(os.path.join(self.output_path,
                                         f"checkpoint_model_{self.step:06d}"), exist_ok=True)

                save_state_dict = {
                    key: state_dict,
                    "step": self.step
                }
                torch.save(save_state_dict, os.path.join(self.output_path,
                                                    f"checkpoint_model_{self.step:06d}", key+".pt"))
                save_state_dict.clear()
                del state_dict
                gc.collect()
                # print("Model saved to", os.path.join(self.output_path,
                #       f"checkpoint_model_{self.step:06d}", "model.pt"))
                print("Model saved to", os.path.join(self.output_path,
                                                     f"checkpoint_model_1120", key+".pt"))


    def fwdbwd_one_step(self, batch, train_generator):
        self.model.eval()  # prevent any randomness (e.g. dropout)

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        text_prompts = batch["prompts"]
        if self.config.i2v:
            clean_latent = None
            image_latent = batch["ode_latent"][:, -1][:, 0:1, ].to(
                device=self.device, dtype=self.dtype)
        else:
            clean_latent = None
            image_latent = None

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        with torch.no_grad():
            conditional_dict = self.model.text_encoder(text_prompts=text_prompts)

            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach() for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

            if self.config.i2v:
                img = batch["img"].to(self.device).squeeze(0)
                clip_fea = self.model.image_encoder(img)
                y = self.model.vae.run_vae_encoder(img)
            else:
                clip_fea = None
                y = None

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
            generator_grad_norm = self.model.generator.clip_grad_norm_(self.max_grad_norm_generator)
            generator_log_dict.update({"generator_loss": generator_loss, "generator_grad_norm": generator_grad_norm})
            return generator_log_dict
        else:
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
            critic_grad_norm = self.model.fake_score.clip_grad_norm_(self.max_grad_norm_critic)
            critic_log_dict.update({"critic_loss": critic_loss, "critic_grad_norm": critic_grad_norm})
            return critic_log_dict

    def generate_video(self, pipeline, prompts, image=None):
        batch_size = len(prompts)
        if image is not None:
            image = image.squeeze(0).unsqueeze(0).unsqueeze(2).to(device="cuda", dtype=torch.bfloat16)
            initial_latent = pipeline.vae.encode_to_latent(image).to(device="cuda", dtype=torch.bfloat16)
            initial_latent = initial_latent.repeat(batch_size, 1, 1, 1, 1)
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames - 1, 16, 60, 104],
                device="cuda",
                dtype=self.dtype
            )
        else:
            initial_latent = None
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames, 16, 60, 104],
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

        while True:
            if self.is_main_process:
                print(f"training step {self.step} ...")
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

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

            self.critic_optimizer.zero_grad(set_to_none=True)
            extras_list = []
            batch = next(self.dataloader)
            extra = self.fwdbwd_one_step(batch, False)
            extras_list.append(extra)
            critic_log_dict = merge_dict_list(extras_list)
            self.critic_optimizer.step()

            self.step += 1

            if (self.step >= self.ema_start_step) and \
                    (self.generator_ema is None) and (self.ema_weight > 0):
                self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            if self.is_main_process:
                wandb_loss_dict = {}
                if TRAIN_GENERATOR:
                    wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                            "dmdtrain_gradient_norm": generator_log_dict.get("dmdtrain_gradient_norm", torch.tensor(0.0)).mean().item()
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

    def _configure_lora_for_model(self, transformer, model_name):
        target_linear_modules = set()
        
        if model_name == 'generator':
            adapter_target_modules = ['WanAttentionBlock']
        elif model_name == 'fake_score':
            adapter_target_modules = ['WanAttentionBlock']
        else:
            raise ValueError(f"Invalid model name: {model_name}")
        
        for name, module in transformer.named_modules():
            if module.__class__.__name__ in adapter_target_modules:
                for full_submodule_name, submodule in module.named_modules(prefix=name):
                    if isinstance(submodule, torch.nn.Linear):
                        target_linear_modules.add(full_submodule_name)
        
        target_linear_modules = list(target_linear_modules)
        
        if self.is_main_process:
            print(f"LoRA target modules for {model_name}: {len(target_linear_modules)} Linear layers")
        
        adapter_type = self.lora_config.get('type', 'lora')
        if adapter_type == 'lora':
            peft_config = peft.LoraConfig(
                r=self.lora_config.get('rank', 16),
                lora_alpha=self.lora_config.get('alpha', None) or self.lora_config.get('rank', 16),
                lora_dropout=self.lora_config.get('dropout', 0.0),
                target_modules=target_linear_modules,
            )
        else:
            raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')
        
        lora_model = peft.get_peft_model(transformer, peft_config)

        if self.config.mixed_precision:
            for name, param in lora_model.named_parameters():
                if 'lora' in name or param.requires_grad:
                    param.data = param.data.to(torch.bfloat16)
            
            if self.is_main_process:
                print(f"LoRA parameters converted to bfloat16 for mixed precision training")

        return lora_model
    
    def _gather_lora_state_dict(self, lora_model):
        opts = StateDictOptions(
            full_state_dict=True,
            cpu_offload=True,
            broadcast_from_rank0=True,
        )
        full, _ = get_state_dict(lora_model, [], options=opts)
        lora_weight = get_peft_model_state_dict(lora_model, state_dict=full)
        rank = dist.get_rank()
        if rank == 0:
            # rank0 拿到完整 dict，直接返回
            result = lora_weight
        else:
            # 非 0 号进程确保不持有引用（full 对非0通常是空或 minimal）
            result = None
            try:
                del lora_weight
            except Exception:
                pass

        # 确保所有 rank 完成（可选）
        dist.barrier()
        # 主进程做额外的垃圾回收以释放内存
        if rank == 0:
            return result
        else:
            gc.collect()
            return None
        return

    def find_latest_checkpoint(self, logdir):
        if not os.path.exists(logdir):
            return None
        
        checkpoint_dirs = []
        for item in os.listdir(logdir):
            if item.startswith("checkpoint_model_") and os.path.isdir(os.path.join(logdir, item)):
                try:
                    step_str = item.replace("checkpoint_model_", "")
                    step = int(step_str)
                    checkpoint_path = os.path.join(logdir, item, "model.pt")
                    if os.path.exists(checkpoint_path):
                        checkpoint_dirs.append((step, checkpoint_path))
                except ValueError:
                    continue
        
        if not checkpoint_dirs:
            return None
        
        checkpoint_dirs.sort(key=lambda x: x[0])
        latest_step, latest_path = checkpoint_dirs[-1]
        return latest_path