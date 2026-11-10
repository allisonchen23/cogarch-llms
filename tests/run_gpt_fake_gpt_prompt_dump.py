"""Build the gpt-6-luna few-shot prompts with --fake_label_mode fake_gpt and
save them to a text file under temp/. No API is contacted: authentication is
stubbed out and no_gpt=True, so only the prompt-building code runs.

Mirrors bash/gpt-6/gpt6_luna/gpt6_luna-reasoning_medium.bash, plus fake_gpt labels.
Intermediate artifacts (label_dictionary.json, pickles, logs) go under debug/.
"""
import argparse
import os
import sys

sys.path.insert(0, "src")

from utils import gpt_utils
from utils.utils import read_file
import gpt_few_shot
from gpt_few_shot import k_shot_gpt_prompting


class PromptsSaved(Exception):
    """Raised once test prompts are on disk, to stop before the request loop."""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv_path", default="data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023.csv")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--n_test", type=int, default=5, help="Number of test prompts to build")
    p.add_argument("--fake_label_mode", type=str, nargs="+", default=["fake_gpt"])
    p.add_argument("--fake_label_seed", type=int, default=0)
    p.add_argument("--experiment_id", default="modern_llms/reasoning-medium-fake_gpt_prompt_dump")
    p.add_argument("--output_path", default=os.path.join("temp", "gpt6_luna_fake_gpt_prompts.txt"))
    return p.parse_args()


def main():
    args = parse_args()
    if args.fake_label_mode == ["none"]:  # no fake labels (original class names)
        args.fake_label_mode = []
    dataset_id = os.path.basename(args.csv_path).split(".csv")[0]

    # Guarantee no API client is built or used
    gpt_utils.authenticate = lambda azure=True, region="us-east": None

    # Capture the save dir so we can read back the prompts the pipeline writes
    save_dirs = []
    orig_write_file = gpt_few_shot.write_file

    def spy_write_file(obj, path, *a, **kw):
        if os.path.basename(path) == "test_prompts.pickle":
            save_dirs.append(os.path.dirname(path))
        out = orig_write_file(obj, path, *a, **kw)
        if os.path.basename(path) == "sample_test_prompt.json":
            raise PromptsSaved()
        return out

    gpt_few_shot.write_file = spy_write_file

    try:
        _run(args, dataset_id)
    except PromptsSaved:
        pass

    save_dir = save_dirs[-1]
    prompts = read_file(os.path.join(save_dir, "test_prompts.pickle"))
    _dump(args, save_dir, prompts)


def _run(args, dataset_id):
    k_shot_gpt_prompting(
        csv_path=args.csv_path,
        use_val=False,
        split_percents=[0.5, 0.1, 0.4],
        class_name_column="category3",
        class_name_extraction_fn=None,
        class_subset=None,
        text_column="tags",
        k=args.k,
        n_test_batch=None,
        min_n_tags=None,
        subset_n_tags=None,
        subset_n_tags_seed=None,
        random_sample_k_mode="seed",
        random_sample_k_seed=0,
        do_mask_label_in_description=True,
        mask_string="[OMIT]",
        fake_label_mode=args.fake_label_mode,
        fake_label_seed=args.fake_label_seed,
        dataset_id=dataset_id,
        shuffle_class_list_seed=None,
        shuffle_tags_seed=None,
        shuffle_train_seed=0,
        shuffle_test_seed=0,
        gpt_prompt_mode="multi_class",
        gpt_response_type="prediction",
        prompt_none=True,
        azure=True,
        region="australia-east",
        gpt_model="gpt-6-luna",
        sleep_buffer=0,
        temperature=1,
        log_frequency=1,
        save_frequency=1,
        n_test=args.n_test,
        seed=0,
        flag_filtered_content=True,
        gpt_4v=False,
        high_image_res=False,
        experiment_id=args.experiment_id,
        overwrite=True,
        debug=True,
        no_gpt=True,
    )



def _dump(args, save_dir, prompts):
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w") as f:
        f.write("# fake_label_mode={} fake_label_seed={} model=gpt-6-luna k={}\n".format(
            args.fake_label_mode, args.fake_label_seed, args.k))
        f.write("# source: {}\n\n".format(save_dir))
        n = min(args.n_test, len(prompts["prompts"]))
        for i in range(n):
            messages, roles = prompts["prompts"][i], prompts["roles"][i]
            f.write("=" * 30 + " PROMPT {} (test sample idx {}) ".format(i, prompts["sample_idxs"][i]) + "=" * 30 + "\n")
            if isinstance(messages, str):
                f.write(messages + "\n")
            else:
                for role, content in zip(roles, messages):
                    f.write("[{}] {}\n".format(role, content))
            f.write("\n")
    print("Wrote {} prompts to {}".format(n, args.output_path))


if __name__ == "__main__":
    main()
