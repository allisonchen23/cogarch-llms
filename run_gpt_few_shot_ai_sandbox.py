import argparse
import os
import sys

sys.path.insert(0, "src")

from gpt_few_shot import get_data_split
from gpt_few_shot_ai_sandbox import (
    REASONING_LEVELS,
    k_shot_gpt_prompting_ai_sandbox,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Text-only few-shot runner for the AI sandbox. "
            "This is a lightweight adapter around the existing project logic "
            "without modifying the original files."
        )
    )
    parser.add_argument("--csv_path", type=str, required=True, help="Path to the CSV dataset")
    parser.add_argument("--k", type=int, default=3, help="Number of examples per class")
    parser.add_argument("--n_test", type=int, default=None, help="Number of test samples to evaluate")
    parser.add_argument("--use_val", action="store_true", help="Use validation split instead of test split")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--experiment_id", type=str, default="", help="Optional experiment ID")
    parser.add_argument("--overwrite", action="store_true", default=False, help="Overwrite saved outputs")
    parser.add_argument("--n_test_batch", type=int, default=None, help="Optional test batch size")
    parser.add_argument("--class_name_column", type=str, default="class_name", help="Column with class labels")
    parser.add_argument("--text_column", type=str, default="description", help="Column with text inputs")
    parser.add_argument("--random_sample_k_seed", type=int, default=0, help="Seed for selecting k-shot examples")
    parser.add_argument("--shuffle_train_seed", type=int, default=None, help="Optional seed for shuffling train examples")
    parser.add_argument("--shuffle_test_seed", type=int, default=0, help="Seed for shuffling test examples")
    parser.add_argument("--mask_label_in_description", action="store_true", help="Mask class labels inside text")
    parser.add_argument("--mask_string", type=str, default="[OMIT]", help="Replacement string used when masking labels")
    parser.add_argument("--region", type=str, default="australia-east", help="Region label used in experiment metadata")
    parser.add_argument("--gpt_model", type=str, default="gpt-6-luna", help="AI sandbox model name")
    parser.add_argument(
        "--reasoning_level",
        type=str,
        default="medium",
        choices=list(REASONING_LEVELS.keys()),
        help="Reasoning effort passed to the gpt-6-luna model",
    )
    parser.add_argument("--no_gpt", action="store_true", help="Do not call the model API")
    parser.add_argument("--debug", action="store_true", help="Use debug folder")
    parser.add_argument("--mode", type=str, default="prompt", choices=["prompt", "split_data"], help="Prompt run or split data generation")
    return parser.parse_args()


def main():
    args = parse_args()

    dataset_id = os.path.basename(args.csv_path).split(".csv")[0]
    split_percents = [0.5, 0.1, 0.4]

    # Mirror the original script's defaults, but keep the runner text-only.
    gpt_prompt_mode = "multi_class"
    gpt_response_type = "prediction"
    prompt_none = True
    azure = True
    region = args.region
    temperature = 1 # default for gpt-6-luna
    sleep_buffer = 0
    log_frequency = 1
    save_frequency = 1
    flag_filtered_content = True

    if args.gpt_model != "gpt-6-luna":
        print(
            "Warning: this adapter is specifically tailored to 'gpt-6-luna'. "
            "Other models may work, but reasoning-level tuning is only applied to the Luna model."
        )

    if args.mode == "split_data":
        get_data_split(
            csv_path=args.csv_path,
            split_percents=split_percents,
            class_name_column=args.class_name_column,
            dataset_id=dataset_id,
            class_name_extraction_fn=None,
            seed=args.seed,
            overwrite=True,
        )
        return

    k_shot_gpt_prompting_ai_sandbox(
        reasoning_level=args.reasoning_level,
        csv_path=args.csv_path,
        use_val=args.use_val,
        split_percents=split_percents,
        class_name_column=args.class_name_column,
        class_name_extraction_fn=None,
        class_subset=None,
        text_column=args.text_column,
        k=args.k,
        n_test_batch=args.n_test_batch,
        min_n_tags=None,
        subset_n_tags=None,
        subset_n_tags_seed=None,
        random_sample_k_mode="seed",
        random_sample_k_seed=args.random_sample_k_seed,
        do_mask_label_in_description=args.mask_label_in_description,
        mask_string=args.mask_string,
        fake_label_mode=[],
        fake_label_seed=None,
        dataset_id=dataset_id,
        shuffle_class_list_seed=None,
        shuffle_tags_seed=None,
        shuffle_train_seed=args.shuffle_train_seed,
        shuffle_test_seed=args.shuffle_test_seed,
        gpt_prompt_mode=gpt_prompt_mode,
        gpt_response_type=gpt_response_type,
        prompt_none=prompt_none,
        azure=azure,
        region=region,
        gpt_model=args.gpt_model,
        sleep_buffer=sleep_buffer,
        temperature=temperature,
        log_frequency=log_frequency,
        save_frequency=save_frequency,
        n_test=args.n_test,
        seed=args.seed,
        flag_filtered_content=flag_filtered_content,
        gpt_4v=False,
        high_image_res=False,
        experiment_id=args.experiment_id,
        overwrite=args.overwrite,
        debug=args.debug,
        no_gpt=args.no_gpt,
    )


if __name__ == "__main__":
    main()
