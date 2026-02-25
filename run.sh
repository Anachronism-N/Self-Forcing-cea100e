torchrun --nnodes=1 --nproc_per_node=1 --standalone compute_vae_latent.py --input_video_folder data/video --output_latent_folder data/latent --model_name Wan2.1-I2V-14B --prompt_folder data/prompt
torchrun --nnodes=1 --nproc_per_node=1 --standalone create_lmdb_14b_shards.py \
--video_path data/video \
--data_path data/latent \
--prompt_path data/prompt \
--lmdb_path data/lmdb_1116

torchrun --nproc_per_node=2 \
--standalone \
train.py \
--config_path configs/self_forcing_1.3b_i2v_dmd.yaml \
--logdir logs/self_forcing_1.3b_i2v_dmd_1029-test \
--no_visualize \
--disable-wandb

torchrun --nproc_per_node=2 \
--standalone \
train.py \
--config_path configs/self_forcing_14b_i2v_dmd_lora_2step.yaml \
--logdir logs/self_forcing_14b_i2v_dmd_lora_2step_1114 \
--no_visualize \
--disable-wandb

torchrun --nproc_per_node=4 \
--standalone \
train.py \
--config_path configs/self_forcing_1.3b_i2v_dmd.yaml \
--logdir logs/self_forcing_1.3b_i2v_dmd_1108 \
--no_visualize \
--disable-wandb


torchrun --nproc_per_node=4 \
--standalone \
train.py \
--config_path configs/self_forcing_1.3b_i2v_dmd_lora.yaml \
--logdir logs/self_forcing_1.3b_i2v_dmd_lora \
--no_visualize \
--disable-wandb


CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 \
--standalone \
train.py \
--config_path configs/self_forcing_1.3b_i2v_dmd_continue.yaml \
--logdir logs/self_forcing_1.3b_i2v_dmd_1106-test-continue \
--no_visualize \
--disable-wandb


CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 \
--standalone \
train.py \
--config_path configs/self_forcing_1.3b_i2v_dmd_continue_2step2.yaml \
--logdir logs/self_forcing_1.3b_i2v_dmd_1029-test-continue-2step-2 \
--no_visualize \
--disable-wandb


torchrun --nproc_per_node=4 \
--standalone \
train.py \
--config_path configs/self_forcing_1.3b_i2v_dmd_2step2.yaml \
--logdir logs/self_forcing_1.3b_i2v_dmd_1103-test-2step-1000-250-new-data \
--no_visualize \
--disable-wandb
#--nproc_per_node=2
#--standalone
#train.py
#--config_path
#configs/self_forcing_1.3b_i2v_dmd.yaml
#--logdir
#logs/self_forcing_1.3b_i2v_dmd
#--no_visualize
#--disable-wandb

--nproc_per_node=2
--standalone
train.py
--config_path
configs/self_forcing_1.3b_i2v_dmd_lora.yaml
--logdir
logs/self_forcing_1.3b_i2v_dmd_lora
--no_visualize
--disable-wandb