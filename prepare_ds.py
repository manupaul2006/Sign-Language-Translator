"""Command-line alias for prepare_external_dataset.py.

Use this filename when your project instructions refer to prepare_ds.py.
All dataset discovery and landmark extraction logic lives in
prepare_external_dataset.py so there is only one implementation to maintain.
"""

from prepare_external_dataset import parse_args, prepare_dataset


if __name__ == "__main__":
    arguments = parse_args()
    prepare_dataset(
        arguments.input.resolve(),
        arguments.output.resolve(),
        debug_failed=arguments.debug_failed,
        skip_jz=arguments.skip_jz,
        max_per_class=arguments.max_per_class,
    )
