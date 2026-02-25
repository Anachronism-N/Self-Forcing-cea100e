from utils.wan_wrapper import WanDiffusionWrapper
from utils.scheduler import SchedulerInterface
from typing import List, Optional
import torch
import torch.distributed as dist


class SelfForcingTrainingPipeline:
    def __init__(self,
                 model_name: str,
                 denoising_step_list: List[int],
                 scheduler: SchedulerInterface,
                 generator: WanDiffusionWrapper,
                 num_frame_per_block=3,
                 independent_first_frame: bool = False,
                 same_step_across_blocks: bool = False,
                 last_step_only: bool = False,
                 num_max_frames: int = 21,
                 context_noise: int = 0,
                 **kwargs):
        super().__init__()
        self.model_name = model_name
        self.scheduler = scheduler
        self.generator = generator
        self.denoising_step_list = denoising_step_list
        if self.denoising_step_list[-1] == 0:
            self.denoising_step_list = self.denoising_step_list[:-1]  # remove the zero timestep for inference

        # Wan specific hyperparameters
        self.num_transformer_blocks = 40 if "14B" in model_name else 30  # TODO: 30 is not default config for 1.3B
        self.num_heads = 40 if "14B" in model_name else 12  # 14B has 40 heads, 1.3B has 12 heads
        self.frame_seq_length = 1560
        self.num_frame_per_block = num_frame_per_block
        self.context_noise = context_noise
        self.i2v = False

        self.kv_cache1 = None
        self.kv_cache2 = None
        self.crossattn_cache = None

        self.independent_first_frame = independent_first_frame
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only
        self.last_step_only = last_step_only
        # KV cache size: original Self-Forcing calculation
        self.kv_cache_size = num_max_frames * self.frame_seq_length

    def generate_and_sync_list(self, num_blocks, num_denoising_steps, device):
        rank = dist.get_rank() if dist.is_initialized() else 0

        if rank == 0:
            # Generate random indices
            indices = torch.randint(
                low=0,
                high=num_denoising_steps,
                size=(num_blocks,),
                device=device
            )
            if self.last_step_only:
                indices = torch.ones_like(indices) * (num_denoising_steps - 1)
        else:
            indices = torch.empty(num_blocks, dtype=torch.long, device=device)

        dist.broadcast(indices, src=0)  # Broadcast the random indices to all ranks
        return indices.tolist()

    def _reset_kv_cache_indices(self, position_tokens: int, device: torch.device):
        """
        Reset KV cache indices to a specific position.
        This is necessary when using gradient checkpointing, as the forward pass
        may be re-run during backward with stale cache indices.
        
        Args:
            position_tokens: The token position to reset the cache to.
                           This should be current_start_frame * frame_seq_length.
            device: The device to use for the tensors.
        """
        for block_index in range(len(self.kv_cache1)):
            self.kv_cache1[block_index]["global_end_index"] = torch.tensor(
                [position_tokens], dtype=torch.long, device=device)
            self.kv_cache1[block_index]["local_end_index"] = torch.tensor(
                [position_tokens], dtype=torch.long, device=device)

    def inference_with_trajectory(
            self,
            noise: torch.Tensor,
            clip_fea: Optional[torch.Tensor] = None,
            y: Optional[torch.Tensor] = None,
            initial_latent: Optional[torch.Tensor] = None,
            return_sim_step: bool = False,
            **conditional_dict
    ) -> torch.Tensor:
        batch_size, num_frames, num_channels, height, width = noise.shape
        

        
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        else:
            # Using a [1, 4, 4, 4, 4, 4, ...] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Store full y tensor for I2V mode - will be sliced per block
        # Hybrid Strategy (KV Cache + Masked Broadcast):
        # - Block 0: Mask=1, Ref=Real (Standard I2V start)
        # - Block 1+: Mask=0, Ref=Real (Broadcast Frame 0's latent, but set mask=0 to force generation)
        # This gives the model explicit reference visual cues at every step while
        # maintaining the correct "generation" semantics via mask=0.
        y_full = y
        
        def slice_y_for_block(y_full, initial_latent, start_frame, num_frames_in_block):
            """Slice y tensor with Hybrid Masked Broadcast strategy.
            
            Logic:
            1. Use initial_latent (Frame 0) as the Reference Content.
            2. For Block 0 (start_frame <= 1): Mask=1 (Conditioning).
            3. For Block 1+ (start_frame > 1): Mask=0.
            """
            if y_full is None:
                return None
            
            sliced_y = []
            # y_full is a list of tensors (one per batch item)
            # initial_latent is a Tensor [B, F, C, H, W]
            
            for i, y_tensor in enumerate(y_full):
                # y_tensor shape: [20, T, H, W]
                
                # Construct frame0 from initial_latent if available
                if initial_latent is not None:
                    # initial_latent[i]: [1, 16, H, W]
                    img_lat = initial_latent[i] 
                    # Permute to [16, 1, H, W]
                    img_lat = img_lat.permute(1, 0, 2, 3)
                    
                    # Get Mask channels from y_tensor (Channel 0-3)
                    # Use first frame mask template
                    mask_template = y_tensor[:4, 0:1] # [4, 1, H, W]
                    
                    # Concat to get [20, 1, H, W]
                    frame0 = torch.cat([mask_template, img_lat], dim=0)
                else:
                    # Fallback for T2V (Use y frame 0)
                    frame0 = y_tensor[:, 0:1] # [20, 1, H, W]
                
                is_first_block = (start_frame == 0)  # Only Frame 0 caching uses Mask=1
                
                if is_first_block:
                    # Frame 0 only: Mask=1 (Strong reference)
                    sliced_y.append(frame0.repeat(1, num_frames_in_block, 1, 1))
                else:
                    # Block 0+: Mask=0 (Allow motion/generation)
                    mask = torch.zeros_like(frame0[:4]).repeat(1, num_frames_in_block, 1, 1)
                    latent = frame0[4:].repeat(1, num_frames_in_block, 1, 1)
                    block_y = torch.cat([mask, latent], dim=0)
                    sliced_y.append(block_y)
            
            return sliced_y

        # Step 1: Initialize KV cache to all zeros
        self._initialize_kv_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )
        self._initialize_crossattn_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )
        # if self.kv_cache1 is None:
        #     self._initialize_kv_cache(
        #         batch_size=batch_size,
        #         dtype=noise.dtype,
        #         device=noise.device,
        #     )
        #     self._initialize_crossattn_cache(
        #         batch_size=batch_size,
        #         dtype=noise.dtype,
        #         device=noise.device
        #     )
        # else:
        #     # reset cross attn cache
        #     for block_index in range(self.num_transformer_blocks):
        #         self.crossattn_cache[block_index]["is_init"] = False
        #     # reset kv cache
        #     for block_index in range(len(self.kv_cache1)):
        #         self.kv_cache1[block_index]["global_end_index"] = torch.tensor(
        #             [0], dtype=torch.long, device=noise.device)
        #         self.kv_cache1[block_index]["local_end_index"] = torch.tensor(
        #             [0], dtype=torch.long, device=noise.device)

        # Step 2: Cache context feature
        current_start_frame = 0
        if initial_latent is not None:
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
            output[:, :1] = initial_latent
            
            y_step2 = slice_y_for_block(y_full, initial_latent, current_start_frame, 1)
            
            with torch.no_grad():
                self.generator(
                    noisy_image_or_video=initial_latent,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                    clip_fea=clip_fea,
                    y=y_step2
                )
            current_start_frame += 1

        # Step 3: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames
        num_denoising_steps = len(self.denoising_step_list)
        exit_flags = self.generate_and_sync_list(len(all_num_frames), num_denoising_steps, device=noise.device)
        start_gradient_frame_index = num_output_frames - 21

        # for block_index in range(num_blocks):
        for block_index, current_num_frames in enumerate(all_num_frames):
            noisy_input = noise[
                :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]
            
            y_block = slice_y_for_block(y_full, initial_latent, current_start_frame, current_num_frames)

            # Step 3.1: Spatial denoising loop
            for index, current_timestep in enumerate(self.denoising_step_list):
                if self.same_step_across_blocks:
                    exit_flag = (index == exit_flags[0])
                else:
                    exit_flag = (index == exit_flags[block_index])  # Only backprop at the randomly selected timestep (consistent across all ranks)
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device,
                    dtype=torch.int64) * current_timestep

                if not exit_flag:
                    # Reset KV cache indices for gradient checkpointing
                    self._reset_kv_cache_indices(current_start_frame * self.frame_seq_length, noisy_input.device)
                    
                    with torch.no_grad():
                        _, denoised_pred = self.generator(
                            noisy_image_or_video=noisy_input,
                            conditional_dict=conditional_dict,
                            timestep=timestep,
                            kv_cache=self.kv_cache1,
                            crossattn_cache=self.crossattn_cache,
                            current_start=current_start_frame * self.frame_seq_length,
                            clip_fea=clip_fea,
                            y=slice_y_for_block(y_full, initial_latent, current_start_frame, current_num_frames)
                        )
                        next_timestep = self.denoising_step_list[index + 1]
                        noisy_input = self.scheduler.add_noise(
                            denoised_pred.flatten(0, 1),
                            torch.randn_like(denoised_pred.flatten(0, 1)),
                            next_timestep * torch.ones(
                                [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                        ).unflatten(0, denoised_pred.shape[:2])
                else:
                    # for getting real output
                    # with torch.set_grad_enabled(current_start_frame >= start_gradient_frame_index):
                    if current_start_frame < start_gradient_frame_index:
                        # Reset KV cache indices for gradient checkpointing
                        self._reset_kv_cache_indices(current_start_frame * self.frame_seq_length, noisy_input.device)
                        
                        with torch.no_grad():
                            _, denoised_pred = self.generator(
                                noisy_image_or_video=noisy_input,
                                conditional_dict=conditional_dict,
                                timestep=timestep,
                                kv_cache=self.kv_cache1,
                                crossattn_cache=self.crossattn_cache,
                                current_start=current_start_frame * self.frame_seq_length,
                                clip_fea=clip_fea,
                                y=slice_y_for_block(y_full, initial_latent, current_start_frame, current_num_frames)
                            )
                    else:
                        # Reset KV cache indices for gradient checkpointing
                        self._reset_kv_cache_indices(current_start_frame * self.frame_seq_length, noisy_input.device)
                        
                        _, denoised_pred = self.generator(
                            noisy_image_or_video=noisy_input,
                            conditional_dict=conditional_dict,
                            timestep=timestep,
                            kv_cache=self.kv_cache1,
                            crossattn_cache=self.crossattn_cache,
                            current_start=current_start_frame * self.frame_seq_length,
                            clip_fea=clip_fea,
                            y=slice_y_for_block(y_full, initial_latent, current_start_frame, current_num_frames)
                        )
                    break

            # Step 3.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Step 3.3: rerun with timestep zero to update the cache
            context_timestep = torch.ones_like(timestep) * self.context_noise
            # add context noise
            denoised_pred = self.scheduler.add_noise(
                denoised_pred.flatten(0, 1),
                torch.randn_like(denoised_pred.flatten(0, 1)),
                context_timestep * torch.ones(
                    [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
            ).unflatten(0, denoised_pred.shape[:2])
            with torch.no_grad():
                self.generator(
                    noisy_image_or_video=denoised_pred,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                    clip_fea=clip_fea,
                    y=slice_y_for_block(y_full, initial_latent, current_start_frame, current_num_frames)
                )

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        # Step 3.5: Return the denoised timestep
        if not self.same_step_across_blocks:
            denoised_timestep_from, denoised_timestep_to = None, None
        elif exit_flags[0] == len(self.denoising_step_list) - 1:
            denoised_timestep_to = 0
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0).item()
        else:
            denoised_timestep_to = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0] + 1].cuda()).abs(), dim=0).item()
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0).item()

        if return_sim_step:
            return output, denoised_timestep_from, denoised_timestep_to, exit_flags[0] + 1

        return output, denoised_timestep_from, denoised_timestep_to

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, self.kv_cache_size, self.num_heads, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, self.kv_cache_size, self.num_heads, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, self.num_heads, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, self.num_heads, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache
