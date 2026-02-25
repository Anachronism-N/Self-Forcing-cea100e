from typing import List, Optional
import torch

from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper, WanCLIPEncoder


class CausalInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            generator=None,
            text_encoder=None,
            vae=None,
            image_encoder=None
    ):
        super().__init__()
        # Get wrapper model name from config (defaults to 14B for backward compatibility)
        wrapper_model_name = getattr(args, 'wrapper_model_name', 'Wan2.1-T2V-14B')
        print(f"Using wrapper model name: {wrapper_model_name}")
        
        # Step 1: Initialize all models
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True, 
            model_name=wrapper_model_name) if generator is None else generator
        self.text_encoder = WanTextEncoder(model_name=wrapper_model_name) if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper(model_name=wrapper_model_name) if vae is None else vae
        
        # Step 1.1: Initialize image encoder for I2V mode
        self.i2v_mode = getattr(args, 'i2v', False)
        if self.i2v_mode:
            self.image_encoder = WanCLIPEncoder(model_name=wrapper_model_name) if image_encoder is None else image_encoder
            print("I2V mode enabled: Image encoder initialized")
        else:
            self.image_encoder = None

        # Step 2: Initialize all causal hyperparmeters
        self.scheduler = self.generator.get_scheduler()
        self.denoising_step_list = torch.tensor(
            args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        self.num_transformer_blocks = len(self.generator.model.blocks)
        self.frame_seq_length = 1560

        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.independent_first_frame = args.independent_first_frame
        self.local_attn_size = self.generator.model.local_attn_size

        print(f"KV inference with {self.num_frame_per_block} frames per block")

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        initial_latent: Optional[torch.Tensor] = None,
        return_latents: bool = False,
        profile: bool = False,
        clear_video_memory: bool = False,
        clip_fea: Optional[torch.Tensor] = None,
        y: Optional[List[torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
            initial_latent (torch.Tensor): The initial latent tensor of shape
                (batch_size, num_input_frames, num_channels, height, width).
                If num_input_frames is 1, perform image to video.
                If num_input_frames is greater than 1, perform video extension.
            return_latents (bool): Whether to return the latents.
            clip_fea (torch.Tensor, optional): CLIP image features for I2V mode.
            y (List[torch.Tensor], optional): VAE encoded first frame for I2V mode.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
                It is normalized to be in the range [0, 1].
        """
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
        conditional_dict = self.text_encoder(
            text_prompts=text_prompts
        )
        
        # Store full y tensor for I2V mode - will be sliced per block
        # Hybrid Strategy (KV Cache + Masked Broadcast):
        # - Block 0: Mask=1, Ref=Real (Standard I2V start)
        # - Block 1+: Mask=0, Ref=Real (Broadcast Frame 0's latent, but set mask=0 to force generation)
        y_full = y  # Keep reference to full y tensor
        
        # Assertion check for I2V mode
        if self.i2v_mode:
            assert clip_fea is not None, "I2V mode requires clip_fea (CLIP image features)"
            assert y is not None, "I2V mode requires y (VAE encoded first frame)"
        
        def slice_y_for_block(y_full, initial_latent, start_frame, num_frames_in_block):
            """Slice y tensor with Hybrid Masked Broadcast strategy.
            
            Logic:
            1. Use initial_latent (Frame 0) as the Reference Content.
            2. For Frame 0 caching (start_frame == 0): Mask=1 (Strong reference)
            3. For Block 0+ (start_frame > 0): Mask=0 (Allow motion/generation)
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
                
                if start_frame == 0:  # Only Frame 0 caching uses Mask=1
                    # Frame 0 only: Mask=1 (Strong reference)
                    sliced_y.append(frame0.repeat(1, num_frames_in_block, 1, 1))
                else:
                    # Block 0+: Mask=0 (Allow motion/generation)
                    mask = torch.zeros_like(frame0[:4]).repeat(1, num_frames_in_block, 1, 1)
                    latent = frame0[4:].repeat(1, num_frames_in_block, 1, 1)
                    
                    # Concat [Mask=0, Ref=Real]
                    block_y = torch.cat([mask, latent], dim=0)
                    sliced_y.append(block_y)
            return sliced_y

        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Set up profiling if requested
        if profile:
            init_start = torch.cuda.Event(enable_timing=True)
            init_end = torch.cuda.Event(enable_timing=True)
            diffusion_start = torch.cuda.Event(enable_timing=True)
            diffusion_end = torch.cuda.Event(enable_timing=True)
            vae_start = torch.cuda.Event(enable_timing=True)
            vae_end = torch.cuda.Event(enable_timing=True)
            block_times = []
            block_start = torch.cuda.Event(enable_timing=True)
            block_end = torch.cuda.Event(enable_timing=True)
            init_start.record()

        # Step 1: Initialize KV cache to all zeros
        if self.kv_cache1 is None:
            self._initialize_kv_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
            self._initialize_crossattn_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
        else:
            # reset cross attn cache
            for block_index in range(self.num_transformer_blocks):
                self.crossattn_cache[block_index]["is_init"] = False
            # reset kv cache
            for block_index in range(len(self.kv_cache1)):
                self.kv_cache1[block_index]["global_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)
                self.kv_cache1[block_index]["local_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)

        # Step 2: Cache context feature
        current_start_frame = 0
        if initial_latent is not None:
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            if self.independent_first_frame or num_input_frames == 1:
                # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
                assert (num_input_frames - 1) % self.num_frame_per_block == 0
                num_input_blocks = (num_input_frames - 1) // self.num_frame_per_block
                output[:, :1] = initial_latent[:, :1]
                self.generator(
                    noisy_image_or_video=initial_latent[:, :1],
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                    clip_fea=clip_fea,
                    y=slice_y_for_block(y_full, initial_latent, current_start_frame, 1)
                )
                current_start_frame += 1
            else:
                # Assume num_input_frames is self.num_frame_per_block * num_input_blocks
                assert num_input_frames % self.num_frame_per_block == 0
                num_input_blocks = num_input_frames // self.num_frame_per_block

            for _ in range(num_input_blocks):
                current_ref_latents = \
                    initial_latent[:, current_start_frame:current_start_frame + self.num_frame_per_block]
                output[:, current_start_frame:current_start_frame + self.num_frame_per_block] = current_ref_latents
                self.generator(
                    noisy_image_or_video=current_ref_latents,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                    clip_fea=clip_fea,
                    y=slice_y_for_block(y_full, initial_latent, current_start_frame, self.num_frame_per_block)
                )
                current_start_frame += self.num_frame_per_block

        if profile:
            init_end.record()
            torch.cuda.synchronize()
            diffusion_start.record()

        # Step 3: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames
        for current_num_frames in all_num_frames:
            if profile:
                block_start.record()

            noisy_input = noise[
                :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]

            # Step 3.1: Spatial denoising loop
            for index, current_timestep in enumerate(self.denoising_step_list):
                print(f"current_timestep: {current_timestep}")
                # set current timestep
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device,
                    dtype=torch.int64) * current_timestep

                if index < len(self.denoising_step_list) - 1:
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

            # Step 3.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Step 3.3: rerun with timestep zero to update KV cache using clean context
            context_timestep = torch.ones_like(timestep) * self.args.context_noise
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

            if profile:
                block_end.record()
                torch.cuda.synchronize()
                block_time = block_start.elapsed_time(block_end)
                block_times.append(block_time)

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        if profile:
            # End diffusion timing and synchronize CUDA
            diffusion_end.record()
            torch.cuda.synchronize()
            diffusion_time = diffusion_start.elapsed_time(diffusion_end)
            init_time = init_start.elapsed_time(init_end)
            vae_start.record()

        # Step 4: Decode the output
        if clear_video_memory:
            generator_device = next(self.generator.parameters()).device
            self.generator.to("cpu")
            self.kv_cache1 = None
            self.crossattn_cache = None
            torch.cuda.empty_cache()
            
        video = self.vae.decode_to_pixel(output, use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        
        # Restore generator to GPU after VAE decode
        if clear_video_memory:
            self.generator.to(generator_device)

        if profile:
            # End VAE timing and synchronize CUDA
            vae_end.record()
            torch.cuda.synchronize()
            vae_time = vae_start.elapsed_time(vae_end)
            total_time = init_time + diffusion_time + vae_time

            print("Profiling results:")
            print(f"  - Initialization/caching time: {init_time:.2f} ms ({100 * init_time / total_time:.2f}%)")
            print(f"  - Diffusion generation time: {diffusion_time:.2f} ms ({100 * diffusion_time / total_time:.2f}%)")
            for i, block_time in enumerate(block_times):
                print(f"    - Block {i} generation time: {block_time:.2f} ms ({100 * block_time / diffusion_time:.2f}% of diffusion)")
            print(f"  - VAE decoding time: {vae_time:.2f} ms ({100 * vae_time / total_time:.2f}%)")
            print(f"  - Total time: {total_time:.2f} ms")

        if return_latents:
            return video, output
        else:
            return video

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []
        if self.local_attn_size != -1:
            # Use the local attention size to compute the KV cache size
            kv_cache_size = self.local_attn_size * self.frame_seq_length
        else:
            # Use the default KV cache size
            kv_cache_size = 32760

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, kv_cache_size, self.generator.model.num_heads, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, self.generator.model.num_heads, 128], dtype=dtype, device=device),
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
                "k": torch.zeros([batch_size, 512, self.generator.model.num_heads, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, self.generator.model.num_heads, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache
