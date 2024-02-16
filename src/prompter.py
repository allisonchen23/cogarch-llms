
import os, sys
# sys.path.insert(0, 'src')
from constants import FAMILY_MAP
from utils import gpt_utils
from utils.utils import write_file, informal_log

class Prompter():
    def __init__(self,
                 model_name,
                 n_test,
                 class_name_column,
                 class_subset,
                 use_images,
                 # Store outputs
                 outputs_dictionary,
                 save_dir,
                 log_path,
                 log_frequency):
        self.model_name = model_name
        self.family_name = FAMILY_MAP[model_name]
        self.n_test = n_test
        self.class_name_column = class_name_column
        self.class_subset = class_subset
        self.use_images = use_images
        # Logging
        self.save_dir = save_dir
        self.log_path = log_path
        self.log_frequency = log_frequency

        # Store 
        
        self.prompt_sizes = []
        self.outputs_dictionary = outputs_dictionary
        self.counter = len(outputs_dictionary)  # Initialize counter with number of samples tested
    def _gpt_build_message(self,
                           step_idx,
                           test_sample_prompt,
                           test_role_list,
                           high_image_res,
                           base64_encoding_cache):
        # Convert prompt -> GPT style message
        if self.use_images:
            message = gpt_utils.build_messages_4v(
                    contents=test_sample_prompt,
                    roles=test_role_list,
                    high_image_res=high_image_res,
                    encoding_cache=base64_encoding_cache
                )
        else:
            message = gpt_utils.build_messages(
                strings=test_sample_prompt,
                roles=test_role_list,
                gpt_model=self.model_name)
        
        if step_idx == 0:
            sample_message_save_path = os.path.join(self.save_dir, 'sample_test_payload.json')
            write_file(message, sample_message_save_path)

        # Calculate prompt size
        prompt_size = gpt_utils.count_messages_token(
            message=message,
            model=self.model_name,
            high_image_res=high_image_res
        )
        self.prompt_sizes.append(prompt_size)

        return message
    def _gpt_prompt_single_sample(self,
                                  step_idx,
                                  sample_idx,
                                  test_sample_prompt,
                                  test_role_list,
                                  test_description,
                                  high_image_res,
                                  base64_encoding_cache):
        message = self._gpt_build_message(
            step_idx=step_idx,
            test_sample_prompt=test_sample_prompt,
            test_role_list=test_role_list,
            high_image_res=high_image_res,
            base64_encoding_cache=base64_encoding_cache
        )
        if (sample_idx, test_description) in self.outputs_dictionary:
            informal_log("Sample {} ({}/{}) already tested".format(
                sample_idx, self.counter + 1, self.n_test), self.log_path)
            # counter += 1 already counted for by using n_tested
            return None

    def prompt_single_sample(self,
                             **kwargs):
        if self.family_name == 'gpt':
            sample_output_dictionary, sample_omit_idxs = self._gpt_prompt_single_sample(
                kwargs
            )