
import os, sys
import time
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
                 max_tokens_response,
                 # Store outputs
                 outputs_dictionary,
                 raw_responses,
                 save_dir,
                 log_path,
                 log_frequency):
        self.model_name = model_name
        self.family_name = FAMILY_MAP[model_name]
        self.n_test = n_test
        self.class_name_column = class_name_column
        self.class_subset = class_subset
        self.use_images = use_images
        self.max_tokens_response = max_tokens_response

        self.openai_client = None

        # Logging
        self.save_dir = save_dir
        self.log_path = log_path
        self.log_frequency = log_frequency

        # Store 
        self.raw_responses = raw_responses
        self.prompt_sizes = []
        self.outputs_dictionary = outputs_dictionary
        self.counter = len(outputs_dictionary)  # Initialize counter with number of samples tested
    
    def gpt_authenticate(self,
                          azure,
                          region):
        self.openai_client = gpt_utils.authenticate(
            azure=azure,
            region=region)
        informal_log("Created OpenAI client", self.log_path)
        return self.openai_client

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
                                  # Building message related
                                  test_sample_prompt,
                                  test_role_list,
                                  test_description,
                                  high_image_res,
                                  base64_encoding_cache,
                                  # Label related
                                  true_test_label,
                                  label_dictionary,
                                  # Subset related
                                  class_subset,
                                  # OpenAI params
                                  no_gpt,
                                  n_attempts,
                                #   openai_client,
                                  temperature,
                                  sleep_buffer,
                                  ):
        message = self._gpt_build_message(
            step_idx=step_idx,
            test_sample_prompt=test_sample_prompt,
            test_role_list=test_role_list,
            high_image_res=high_image_res,
            base64_encoding_cache=base64_encoding_cache
        )
        if (sample_idx, test_description) in self.outputs_dictionary:
            informal_log("Sample {} ({}/{}) already tested".format(
                sample_idx, step_idx + 1, self.n_test), self.log_path)
            # counter += 1 already counted for by using n_tested
            return None
        
        assert step_idx == self.counter
        # Get masked label
        try: 
            masked_test_label = label_dictionary[true_test_label]
        except:
            masked_test_label = None

        # Log step
        if step_idx % self.log_frequency == 0:
            informal_log('Sample {}/{}: Index {} ({} ({})): {}'.format(
                self.counter + 1, 
                self.n_test, 
                sample_idx, 
                true_test_label, 
                masked_test_label, 
                test_description), self.log_path)
        # Skip if not part of class subset
        if class_subset is not None and masked_test_label is None:
            informal_log('\tLabel {} not part of class subset. Skipping'.format(true_test_label), 
                         self.log_path)
            return None
        
        if no_gpt:
            prediction = 'N/A'
        else:
            try:
                response = gpt_utils.submit_request_multi_tries(
                    n_attempts=n_attempts,
                    messages=message,
                    client=self.openai_client,
                    model=self.model_name,
                    temperature=temperature,
                    max_tokens=self.max_tokens_response,
                    retry_timeout=30,
                    log_path=self.log_path
                )
            except Exception as e:
                # Prompt filtering error
                if 'filter' in str(e) and 'modify' in str(e):
                    print("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
                        sample_idx, test_sample_prompt)
                    )

                    # outputs_dictionary = None
                    omit_idxs = [sample_idx]
                # Reaching here means a different type of error
                informal_log('{} See log for details.'.format(e), self.log_path)
                return omit_idxs
            time.sleep(sleep_buffer)
            prediction = gpt_utils.get_response_strings(
                response,
                gpt_model=self.model_name)[0]
            
        self.raw_responses.append(prediction)
            
        # sample_outputs_dictionary = {}
        self.outputs_dictionary[(sample_idx, test_description)] = {
            'idx': sample_idx,
            'label': masked_test_label,
            'prediction': prediction,
        }
        omit_idxs = []
        self.counter += 1
        return omit_idxs

    def _gpt_prompt_batched_sample(self,
                                   step_idx,
                                   sample_idxs,
                                   # Building mesage related
                                   test_sample_prompt,
                                   test_role_list,
                                   high_image_res,
                                   base64_encoding_cache,
                                   test_descriptions
                                   ):
        message = self._gpt_build_message(
            step_idx=step_idx,
            test_sample_prompt=test_sample_prompt,
            test_role_list=test_role_list,
            high_image_res=high_image_res,
            base64_encoding_cache=base64_encoding_cache)
        
        return
    
    def prompt_single_sample(self,
                             **kwargs):
        '''
        
        Returns:
            None : if sample wasn't run due to already being stored
            list[int] : sample idxs that should be omitted due to filtering
        '''
        if self.family_name == 'gpt':
            assert self.openai_client is not None, "Need to call Prompter.gpt_authenticate()"
            omit_idxs = self._gpt_prompt_single_sample(
                **kwargs
            )
            return omit_idxs
        else:
            raise ValueError("Single prompting not yet supported for {}".format(self.family_name))
        
    def prompt_batched_sample(self,
                              **kwargs):
        '''
        
        '''
        if self.family_name == 'gpt':
            assert self.openai_client is not None, "Need to call Prompter.gpt_authenticate()"
            omit_idxs = self._gpt_prompt_batched_sample(
                **kwargs
            )
            return omit_idxs
        else:
            raise ValueError("Batched prompting not yet supported for {}".format(self.family_name))