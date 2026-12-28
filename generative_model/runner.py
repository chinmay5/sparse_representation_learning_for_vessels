"""Run the occupancy and feature flow commands.
   main : Is used for loading the merged config and dispatching the command it selects.
"""

import os
# export SPARSE_ATTN_BACKEND=xformers
os.environ['SPARSE_ATTN_BACKEND'] = 'xformers'

COMMANDS = ("train-occupancy", "train-features", "generate")


def main() -> None:
    import sys

    from omegaconf import OmegaConf

    from environment_setup import load_file_config

    from .run import generate, train

    # Project config (configs/local or configs/cluster). Overrides may only set keys that already exist.
    config = load_file_config()
    OmegaConf.set_struct(config, True)
    config = OmegaConf.merge(config, OmegaConf.from_cli(sys.argv[1:]))
    OmegaConf.set_struct(config, False)
    if config.command not in COMMANDS:
        raise ValueError(f"Set command=<{'|'.join(COMMANDS)}>, got command={config.command!r}")
    if config.command == "generate":
        generate(config)
    else:
        train(config.command.removeprefix("train-"), config)


if __name__ == "__main__":
    main()
