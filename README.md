# Experiments-for-Latent-Reasoning-And-Looped-Transformers
Experiments for latent reasoning and looped transformers

Any created or generated `.yaml` files can be run in bash like this: 
`python assembly-registers-task/run.py --config assembly-registers-task/configs/arithmetic_copy_load_8.yaml`

To override parameters in the files
`python assembly-registers-task/run.py --config assembly-registers-task/configs/arithmetic_copy_load_8.yaml --batch_size 64`

If you face any issues with parallel datagen, please consult the note on torch.multiprocessing in the `assembly-registers-task/src/train.py` to make it work on your setup.
