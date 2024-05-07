
from fastchat.model import load_model, get_conversation_template
from llava.conversation import conv_templates as llava_conv_templates
from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    IMAGE_PLACEHOLDER,
)
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token, process_images

import numpy as np
import os, sys
import re
import time
import torch

from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
# sys.path.insert(0, 'src')
from constants import FAMILY_MAP, CONTEXT_WINDOW_SIZE
from utils import gpt_utils, claude_utils, llama_utils
from utils.model_utils import prepare_device
from utils.utils import write_file, informal_log, save_image
from utils import llama_utils


class Prompter():
    def __init__(self,
                 model_name,
                 k,
                 n_test,
                 n_test_batch,
                 class_name_column,
                 class_subset,
                 use_images,
                 max_tokens_response,
                 query_mode,
                 probability_mode, # only relevant for query_mode=probability
                 no_model,
                 # Store outputs
                 outputs_dictionary,
                 raw_responses,
                 save_dir,
                 log_path,
                 log_frequency):
        self.model_name = model_name
        self.family_name = FAMILY_MAP[model_name]
        self.k = k
        self.n_test = n_test
        self.class_name_column = class_name_column
        self.class_subset = class_subset
        self.use_images = use_images
        self.max_tokens_response = max_tokens_response
        self.no_model = no_model

        # For GPT/Claude
        self.client = None
        # For LLaMA/LLaVA
        self.device = None
        self.tokenizer = None
        self.model = None

        assert query_mode in ['prompt', 'probability']
        if (self.family_name == 'gpt' or self.family_name == 'claude') and query_mode == 'probability':
            raise ValueError("Probability not supported with {} models".format(self.family_name))
        self.query_mode = query_mode
        self.probability_mode = probability_mode
        if self.query_mode == 'probability':
            assert self.probability_mode is not None, "Must pass in probability mode if using LLaMA and query_mode is probability"
        else: # If prompting, no probability_mode
            self.probability_mode = None
        self.conditional_lls = None # For DCPMI

        # Batching
        self.n_test_batch = n_test_batch
        if n_test_batch is not None:
            self.n_batches = n_test // n_test_batch
            if n_test % n_test_batch != 0:
                self.n_batches += 1
        else:
            self.n_batches = None

        # Logging
        self.save_dir = save_dir
        self.log_path = log_path
        self.log_frequency = log_frequency

        # Store 
        self.raw_responses = raw_responses
        self.prompt_sizes = []
        if self.family_name == 'claude':
            self.costs = []
        else:
            self.costs = None
        self.outputs_dictionary = outputs_dictionary
        self.counter = len(outputs_dictionary)  # Initialize counter with number of samples tested
        self.n_omitted = 0  # because if we add one to sample_omit_idxs, it messes up the counting
    
    def gpt_authenticate(self,
                          azure,
                          region):
        self.client = gpt_utils.authenticate(
            azure=azure,
            region=region)
        informal_log("Created OpenAI client", self.log_path)
        return self.client
    
    def claude_authenticate(self):
        self.client = claude_utils.authenticate()
    
    def get_model(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        n_gpu = torch.cuda.device_count()
        if self.no_model:
            return
        
        if self.family_name == 'llama':
            if self.query_mode == 'prompt':
                if 'llava' in self.model_name:
                    self.tokenizer, self.model, self.image_processor, self.context_length = load_pretrained_model(
                        model_path=self.model_name,
                        model_base=None,
                        model_name=get_model_name_from_path(self.model_name),
                        device=self.device
                    )
                else:
                    self.model, self.tokenizer = load_model(
                        model_path=self.model_name,
                        device=self.device,
                        num_gpus=n_gpu,
                        max_gpu_memory="48GiB"
                    )
                # self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side='left')
                # self.model = AutoModelForCausalLM.from_pretrained(self.model_name).to(self.device)
                # Default values are 1.0 to avoid warnings about setting do_sample and temperature
                self.model.generation_config.temperature = 0.0
                self.model.generation_config.top_p = 1.0
            else:
                self.model = llama_utils.ProbabilityPredictor(
                    log_path=self.log_path
                )
                self.model.load(
                    model_id=self.model_name,
                    device=self.device,
                )
        elif self.family_name == 'mistral':
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map='auto'
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        else:
            raise ValueError("Model family {} not supported in Prompter.get_model()".format(self.model_name))
            
    def _precompute_conditional(self,
                               response_stem,
                               class_list):
        '''
        Only needs to be called if self.probability_mode == 'DCPMI'
        '''
        if "DCPMI" not in self.probability_mode:
            return
        
        if self.model is None:
            raise ValueError("Need to call get_model() first")
        # if 'mean' in self.probability_mode:
        self.conditional_lls = self.model.compute_avg_log_likelihood(
            prompt=response_stem,
            responses=class_list
        )
        # else: 
        #     # Save masked log-likelihoods
        #     conditional_lls = self.model.compute_response_log_likelihood(
        #         prompt=response_stem,
        #         responses=class_list,
        #         add_eos_token=True
        #     )
        #     self.conditional_lls = []
            
        #     # Save a list of the log-likelihoods of response tokens for each input
        #     for conditional_ll in conditional_lls:
        #         # response_conditional_lls = []
        #         nonzero_idxs = torch.nonzero(conditional_ll).squeeze(dim=-1)
        #         response_conditional_lls = conditional_ll[nonzero_idxs]
        #         self.conditional_lls.append(response_conditional_lls.clone().detach())


    def _update_outputs_dictionary(self,
                                   sample_idx,
                                   test_description,
                                   masked_test_label,
                                   prediction,
                                   probability_outputs=None,
                                   ):
        '''
        Add sample to outputs_dictionary and update counter if it doesn't already exist

        '''
        if (sample_idx, test_description) not in self.outputs_dictionary:
            self.counter += 1
        self.outputs_dictionary[(sample_idx, test_description)] = {
            'idx': sample_idx,
            'label': masked_test_label,
            'prediction': prediction
        }
        if probability_outputs is not None:
            self.outputs_dictionary[(sample_idx, test_description)][self.probability_mode] = probability_outputs.cpu()

    '''
    GPT prompters
    '''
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
    
    
    def gpt_prompt_single_sample(self,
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
                                #   no_gpt,
                                  n_attempts,
                                #   client,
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
        # if (sample_idx, test_description) in self.outputs_dictionary:
        #     informal_log("Sample {} ({}/{}) already tested".format(
        #         sample_idx, step_idx + 1, self.n_test), self.log_path)
        #     return None

        assert step_idx == self.counter + self.n_omitted
        # Get masked label
        try: 
            masked_test_label = label_dictionary[true_test_label]
        except:
            masked_test_label = None

        # Skip if not part of class subset
        if class_subset is not None and masked_test_label is None:
            informal_log('\tLabel {} not part of class subset. Skipping'.format(true_test_label), 
                         self.log_path)
            self.n_omitted += 1
            return None
        # Log step
        if step_idx % self.log_frequency == 0:
            informal_log('Sample {}/{}: Index {} ({} ({})): {}'.format(
                self.counter + 1, 
                self.n_test, 
                sample_idx, 
                true_test_label, 
                masked_test_label, 
                test_description), self.log_path)
        
        
        if self.no_model:
            prediction = 'N/A'
        else:
            try:
                response = gpt_utils.submit_request_multi_tries(
                    n_attempts=n_attempts,
                    messages=message,
                    client=self.client,
                    model=self.model_name,
                    temperature=temperature,
                    max_tokens=self.max_tokens_response,
                    retry_timeout=30,
                    log_path=self.log_path
                )
            except Exception as e:
                # Prompt filtering error
                if 'filter' in str(e) and 'modify' in str(e):
                    informal_log("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
                        sample_idx, test_sample_prompt), self.log_path
                    )

                    # outputs_dictionary = None
                    omit_idxs = [sample_idx]
                    self.n_omitted += 1
                # Reaching here means a different type of error
                informal_log('{} See log for details.'.format(e), self.log_path)
                return omit_idxs
            time.sleep(sleep_buffer)
            prediction = gpt_utils.get_response_strings(
                response,
                gpt_model=self.model_name)[0]
            
        self.raw_responses.append(prediction)
            
        # self.outputs_dictionary[(sample_idx, test_description)] = {
        #     'idx': sample_idx,
        #     'label': masked_test_label,
        #     'prediction': prediction,
        # }
        # self.counter += 1

        self._update_outputs_dictionary(
            sample_idx=sample_idx,
            test_description=test_description,
            masked_test_label=masked_test_label,
            prediction=prediction
        )

        omit_idxs = []
        return omit_idxs

    def _gpt_extract_batched_predictions(self,
                                         response_string,
                                         prompt):

        '''

        Arg(s):
            response : openai.ChatCompletion
            gpt_model : str
            prompt : list[str]

        Returns:
            list[str]
        '''
        # Extract just the test descriptions and convert to list
        if type(prompt[-1]) == str:
            descriptions = prompt[-1].split('\n')

        # In the case of using images, not text
        elif type(prompt[-1]) == list:
            nums = prompt[-1][::2]
            filenames = prompt[-1][1::2]
            descriptions = [num + filename for num, filename in zip(nums, filenames)]

        # Make sure all are lowercase
        response_string.lower()
        # Split by new lines
        responses = response_string.split('\n')

        # Remove the numbering in front and turn any spaces -> _
        predictions_dictionary = {}
        for idx, response in enumerate(responses):
            try:
                num, prediction = response.split(': ')
            except: # Bad formatting from GPT
                # Check if the number of predictions corresponds with the number of descriptions.
                # If so, manually correct the numbering, otherwise, not much we can do
                if len(responses) == len(descriptions):
                    corresponding_description = descriptions[idx]
                    num = corresponding_description.split(': ')[0]
                else:
                    continue
            prediction = prediction.replace(' ', '_')
            predictions_dictionary[num] = prediction

        
        # Match predictions to the corresponding prompts
        processed_predictions = []
        for description in descriptions:
            description = description.split(': ')
            num = description[0]
            if num in predictions_dictionary:
                processed_predictions.append(predictions_dictionary[num])
            else:
                processed_predictions.append(response_string)  # Append the whole darn response?
        return processed_predictions
    
    def gpt_prompt_batched_samples(self,
                                   step_idx,
                                   sample_idxs,
                                   # Building message related
                                   test_sample_prompt,
                                   test_role_list,
                                   high_image_res,
                                   base64_encoding_cache,
                                   test_descriptions,
                                   # Label related
                                   true_test_labels,
                                   label_dictionary,
                                   # OpenAI params
                                #    no_gpt,
                                   n_attempts,
                                   temperature,
                                   sleep_buffer,
                                   flag_filtered_content,
                                   ):
        message = self._gpt_build_message(
            step_idx=step_idx,
            test_sample_prompt=test_sample_prompt,
            test_role_list=test_role_list,
            high_image_res=high_image_res,
            base64_encoding_cache=base64_encoding_cache)
            
        # Get Masked Labels
        true_test_labels = true_test_labels.to_list()
        masked_test_labels = []
        for true_label in true_test_labels:
            try:
                masked_test_labels.append(label_dictionary[true_label])
            except:
                masked_test_labels.append(None)

        # Logging
        if step_idx % self.log_frequency == 0:
            informal_log("Step {}/{}: Testing sample idxs {}".format(
                step_idx + 1,
                self.n_batches,
                sample_idxs
            ), self.log_path)
            # Log each sample in the batch
            for sample_idx, true_label, masked_label, description in zip(
                sample_idxs, true_test_labels, masked_test_labels, test_descriptions
            ):
                informal_log("Index {} ({} ({})) {}".format(
                    sample_idx,
                    true_label,
                    masked_label,
                    description
                ), self.log_path)
            # This print statement is here for easier looking at the batching outputs
            informal_log("Recap Step {}/{}: Testing sample idxs {}".format(
                step_idx + 1,
                self.n_batches,
                sample_idxs
            ), self.log_path)

        if self.no_model:
            predictions = ['N/A' for _ in range(len(sample_idxs))]
            response_string = None
        else:
            assert type(test_sample_prompt) == list
            try:
                response = gpt_utils.submit_request_multi_tries(
                    n_attempts=n_attempts,
                        messages=message,
                        client=self.client,
                        model=self.model_name,
                        temperature=temperature,
                        max_tokens=self.max_tokens_response,
                        retry_timeout=30,
                        log_path=self.log_path
                    )
            except Exception as e:
                # Prompt filtering error
                if 'filter' in str(e) and 'modify' in str(e):
                    informal_log("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
                        sample_idx, test_sample_prompt), self.log_path
                    )
                    # If flag_filtered_content is set, don't let it cause an exception, treat as if predicted 'content_filtered'
                    if flag_filtered_content:
                        outputs_dictionary = {}
                        for sample_idx, description, masked_label in zip(sample_idxs, test_descriptions, masked_test_labels):
                            outputs_dictionary[(sample_idx, description)] = {
                                'idx': sample_idx,
                                'label': masked_label,
                                'prediction': 'content_filtered'
                            }
                        omit_idxs = []
                        return omit_idxs
                    omit_idxs = None # TODO: Not sure how to handle this yet--omit all of them?
                # Reaching here means a different type of error
                informal_log('{} See log for details.'.format(e), self.log_path)
                return e
            time.sleep(sleep_buffer)

            response_string = gpt_utils.get_response_strings(
                response=response,
                gpt_model=self.model_name)[0]
            
            predictions = self._gpt_extract_batched_predictions(
                response_string=response_string,
                prompt=test_sample_prompt)
            
            # Add outputs to outputs_dictionary, but only those with descriptions/labels in case batch is cut short
            for sample_idx, description, masked_label, prediction in zip(sample_idxs, test_descriptions, masked_test_labels, predictions):
                # # Update counter
                # if (sample_idx, description) not in self.outputs_dictionary:
                #     self.counter += 1
                # # Add to dictionary or override existing entry
                # self.outputs_dictionary[(sample_idx, description)] = {
                #     'idx': sample_idx,
                #     'label': masked_label,
                #     'prediction': prediction
                # }
                self._update_outputs_dictionary(
                    sample_idx=sample_idx,
                    test_description=description,
                    masked_test_label=masked_label,
                    prediction=prediction
                )
            omit_idxs = []

        # self.counter += len(test_descriptions)
        self.raw_responses.append(response_string)
            
        return omit_idxs
    
    '''
    LLaVA/LLaMA & Mistral prompters
    '''

    def _llama_build_message(self, 
                            #  step_idx,
                             test_sample_prompt,
                             test_role_list,
                             image_encoding_cache):
        '''
        Arg(s):
            step_idx : int
            test_sample_prompt : list[str]
            test_role_list : list[str]
        '''
        test_role_list = [role.upper() for role in test_role_list]
        if 'vicuna' in self.model_name:
            if test_role_list[0] == 'SYSTEM':
                system_message = test_sample_prompt[0]
                start_idx = 1
            else:
                system_message = ""
                start_idx = 0
            
            if 'llava' in self.model_name:
                conversation_mode = llama_utils.get_conversation_mode(self.model_name)
                conversation = llava_conv_templates[conversation_mode].copy()
                conversation.system = system_message
            else:
                conversation = get_conversation_template(self.model_name)
                conversation.system_message = system_message

            has_image = False
            if self.use_images:
                images_tensor = None
                for role, message in zip(test_role_list[start_idx:], test_sample_prompt[start_idx:]):
                    if type(message) == list:
                        assert role == 'USER', "Cannot have images with ASSISTANT role"
                        # Unpack tuple
                        message, filename = message
                        images = [image_encoding_cache[filename]]
                        images_sizes = [image.size for image in images]
                        # We only expect 1 image per prompt
                        assert images_tensor is None
                        images_tensor = process_images(
                            images=images,
                            image_processor=self.image_processor,
                            model_cfg=self.model.config
                        )
                        # Token processing for text
                        # Check if image place holder exists and replace with appropriate tokens
                        # https://github.com/haotian-liu/LLaVA/blob/main/llava/eval/run_llava.py#L61-L65
                        if message is not None and IMAGE_PLACEHOLDER in message:
                            # assert self.use_images, "Flag self.use_images is False but found image token in prompt"
                            if not has_image:
                                if self.model.config.mm_use_im_start_end:
                                    image_token_replacement = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
                                    message = re.sub(IMAGE_PLACEHOLDER, image_token_replacement, message)
                                else:
                                    message = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, message)
                                has_image = True
                    conversation.append_message(role, message)
                assert images_tensor is not None, "use_images flag is true, but no images in prompt"
                
                message_string = conversation.get_prompt()

                return message_string, images_tensor, images_sizes

            else:
                for role, message in zip(test_role_list[start_idx:], test_sample_prompt[start_idx:]):
                    # Check if image place holder exists and replace with appropriate tokens
                    # https://github.com/haotian-liu/LLaVA/blob/main/llava/eval/run_llava.py#L61-L65
                    # if message is not None and IMAGE_PLACEHOLDER in message:
                    #     assert self.use_images, "Flag self.use_images is False but found image token in prompt"
                    #     if not has_image:
                    #         if self.model.config.mm_use_im_start_end:
                    #             image_token_replacement = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
                    #             message = re.sub(IMAGE_PLACEHOLDER, image_token_replacement, message)
                    #         else:
                    #             message = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, message)
                    #         has_image = True
                    #     else:
                    #         raise ValueError("LLaVA does not support multiple images")
                    conversation.append_message(role, message)

                message_string = conversation.get_prompt()
        else:
            raise ValueError("Model {} not yet supported".format(self.model_name))
        # if step_idx == 0:
        #     sample_message_save_path = os.path.join(self.save_dir, 'sample_test_payload.json')
        #     write_file(message_string, sample_message_save_path)
        return message_string
    
    def _mistral_build_message(self,
                               test_sample_prompt,
                               test_role_list):
        '''
        Given tokenizer, strings and roles, generate correct prompting format

        Returns:
            message_string : str
        '''
        messages = []
        
        # No system message support (despite https://github.com/chujiezheng/chat_templates/blob/main/README.md)
        if test_role_list[0] == 'system':
            system_message = test_sample_prompt[0].strip() + '\n\n'
            test_role_list = test_role_list[1:]
            test_sample_prompt = test_sample_prompt[1:]
        else:
            system_message = ''
        
        # Remove None from last message and use "generation_prompt" instead
        if test_sample_prompt[-1] == None:
            test_sample_prompt = test_sample_prompt[:-1]
            test_role_list = test_role_list[:-1]
            add_generation_prompt = True
        else:
            add_generation_prompt = False
        
        # Follow logic from https://github.com/chujiezheng/chat_templates/blob/main/chat_templates/mistral-instruct.jinja
        for idx, (role, content) in enumerate(zip(test_role_list, test_sample_prompt)):
            if idx == 0:
                messages.append({
                    'role': role,
                    'content': system_message + content
                })
            else:
                messages.append({
                    'role': role,
                    'content': content
                })
            
        message_string = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

        return message_string
    
    def _llama_prompt_query(self,
                            step_idx,
                            test_sample_prompt,
                            test_role_list,
                            image_encoding_cache):
        '''
        Obtain predictions using ChatCompletion Querying methods

        Returns:
            prediction : str
        '''
        if self.family_name == 'llama':

            message = self._llama_build_message( 
                # step_idx=step_idx,
                test_sample_prompt=test_sample_prompt,
                test_role_list=test_role_list,
                image_encoding_cache=image_encoding_cache)
            if self.use_images:
                message, images_tensor, images_size = message
                
        elif self.family_name == 'mistral':
            message = self._mistral_build_message(
                test_sample_prompt=test_sample_prompt,
                test_role_list=test_role_list)
            
        if step_idx == 0:
            sample_message_save_path = os.path.join(self.save_dir, 'sample_test_payload.json')
            write_file(message, sample_message_save_path)
            if self.use_images:
                sample_image_save_path = os.path.join(self.save_dir, 'sample_image.png')
                save_image(images_tensor, sample_image_save_path)

        # Tokenize inputs
        if 'llava' in self.model_name:
            input_ids = (tokenizer_image_token(
                prompt=message,
                tokenizer=self.tokenizer,
                image_token_index=IMAGE_TOKEN_INDEX,
                return_tensors='pt').unsqueeze(0).to(self.device)
            )
            if self.use_images:
                raise ValueError("Images not yet supported with LLaVA (it's IP)")
            else:
                images = None
                image_sizes = None
            n_tokens = input_ids.shape[-1]
        else:
            inputs = self.tokenizer(message, return_tensors='pt', padding=False)
            inputs = inputs.to(self.device)
            input_tokens = inputs['input_ids']
            n_tokens = input_tokens.shape[-1]
            

        # Check that the token length is under the limit
        if not llama_utils.under_token_limit(n_tokens, self.model_name):
            raise ValueError("Input length {} exceeds {} token limit ({})".format(
                n_tokens, self.model_name, CONTEXT_WINDOW_SIZE[self.model_name]
            ))
        informal_log("Token length: {}".format(n_tokens), self.log_path)
        
        self.prompt_sizes.append(n_tokens)

        try:
            with torch.inference_mode():
                if 'llava' in self.model_name:
                    output_ids = self.model.generate(
                        inputs=input_ids,
                        images=images,
                        image_sizes=image_sizes,
                        do_sample=False,
                        max_new_tokens=self.max_tokens_response,
                        use_cache=True
                        # temperature=False,
                        # top_p=False,
                    )
                    output_start_idx = 0
                else:
                    output_ids = self.model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=self.max_tokens_response,
                        # temperature=False,
                        # top_p=False,
                    )
                    output_start_idx = n_tokens
                    

                    
        except Exception as e:
            if "CUDA out of memory" in str(e):
                informal_log("Token count: {}".format(n_tokens))
            raise Exception(e)
        prediction = self.tokenizer.decode(
            output_ids[0][output_start_idx:],
            skip_special_tokens=True,
            spaces_between_special_tokens=False
        )
        
        return prediction
    
    def _llama_probability_query(self,
                                step_idx,
                                test_sample_prompt,
                                test_role_list,
                                class_list,
                                batch_size):
        '''
        Utilize probability to obtain the prediction
        '''

        prompt_stem = self._llama_build_message( 
            test_sample_prompt=test_sample_prompt,
            test_role_list=test_role_list)
        if step_idx == 0:
            sample_message_save_path = os.path.join(self.save_dir, 'sample_test_payload.json')
            write_file(prompt_stem, sample_message_save_path)

        # Compute perplexities
        if self.probability_mode == 'perplexity': 
            # Create prompts from template
            prompts = []
            for class_name in class_list:
                prompt = prompt_stem + "{}".format(class_name)
                prompts.append(prompt)
                
            result = self.model.compute_perplexity(
                add_start_token=False,
                predictions=prompts,
                batch_size=batch_size
            )

            probability_outputs = np.array(result['perplexities'])
            # Select class with lowest perplexity
            prediction_idx = np.argmin(probability_outputs)
        elif self.probability_mode == 'avg_log_likelihood':
            probability_outputs = self.model.compute_avg_log_likelihood(
                prompt=prompt_stem,
                responses=class_list,
                batch_size=batch_size
            )
            prediction_idx = np.argmax(probability_outputs.cpu())
        elif 'DCPMI' in self.probability_mode:
            if self.conditional_lls is None:
                llm_response_stem = test_sample_prompt[-1] if test_sample_prompt[-1] is not None else ""
                if test_sample_prompt[0] == "":
                    response_stem = llm_response_stem
                else:
                    response_stem = self._llama_build_message(
                        test_sample_prompt=[test_sample_prompt[0], llm_response_stem], # Instructions + response_stem
                        test_role_list=[test_role_list[0], test_role_list[-1]],
                    )
                
                self._precompute_conditional(
                    response_stem=response_stem,  # stem is the start to LLM response (+instructions if applicable)
                    class_list=class_list
                )

            # Returns 1 number for each category name
            hypothesis_lls = self.model.compute_avg_log_likelihood(
                prompt=prompt_stem,
                responses=class_list,
                batch_size=batch_size
            )

            probability_outputs = hypothesis_lls - self.conditional_lls
            prediction_idx = np.argmax(probability_outputs.cpu())
        else:
            raise ValueError("Probability mode '{}' not supported".format(self.probability_mode))
        
        prediction = class_list[prediction_idx]

        return prediction, probability_outputs

    
    def llama_prompt_single_sample(self,
                                  step_idx,
                                  sample_idx,
                                  # Building message related
                                  test_sample_prompt,
                                  test_role_list,
                                  test_description,
                                  image_encoding_cache,
                                  # Label related
                                  true_test_label,
                                  label_dictionary,
                                  # Subset related
                                  class_subset
                                  
                                  ):
        '''
        Query LLaMA/Vicuna either using regular prompting or perplexity classification
        '''
        assert step_idx == self.counter + self.n_omitted

        # Get masked label
        try: 
            masked_test_label = label_dictionary[true_test_label]
        except:
            masked_test_label = None

        # Skip if not part of class subset
        if class_subset is not None and masked_test_label is None:
            informal_log('\tLabel {} not part of class subset. Skipping'.format(true_test_label), 
                         self.log_path)
            return None
        # Log step
        if step_idx % self.log_frequency == 0:
            informal_log('Sample {}/{}: Index {} ({} ({})): {}'.format(
                self.counter + 1, 
                self.n_test, 
                sample_idx, 
                true_test_label, 
                masked_test_label, 
                test_description), self.log_path)
        
    
        if self.no_model:
            prediction = 'N/A'
            probability_outputs = None
        else:
            if self.query_mode == 'prompt':
                prediction = self._llama_prompt_query(
                    step_idx=step_idx,
                    test_sample_prompt=test_sample_prompt,
                    test_role_list=test_role_list,
                    image_encoding_cache=image_encoding_cache)
                probability_outputs = None
            elif self.query_mode == 'probability': 
                class_list = list(sorted(label_dictionary.values()))
                # Determine batch size by number of examples in prompt
                if self.k * len(class_list) > 30:
                    batch_size = 2
                else:
                    batch_size = 16
                success = False
                # Reduce batch size in half if out of memory error until batch size is too small
                while not success:
                    try: 
                        prediction, probability_outputs = self._llama_probability_query(
                            step_idx=step_idx,
                            test_sample_prompt=test_sample_prompt,
                            test_role_list=test_role_list,
                            class_list=class_list,
                            batch_size=batch_size,
                            # normalize=self.normalize
                        )
                        success = True
                    except Exception as e:
                        if batch_size > 1 and ('OutOfMemoryError' in str(e) or 'CUDA' in str(e)):
                            batch_size /= 2
                            informal_log("Ran out of memory, reducing batch_size by half to {} and trying again",format(batch_size), self.log_path)
                        else:
                            informal_log(e, self.log_path)
                            raise Exception(e)
                            break
            else:
                raise ValueError("Query mode {} not supported".format(self.query_mode))

        self.raw_responses.append(prediction)

        # Update outputs dictionary and counter
        self._update_outputs_dictionary(
            sample_idx=sample_idx,
            test_description=test_description,
            masked_test_label=masked_test_label,
            prediction=prediction,
            probability_outputs=probability_outputs
        )
        omit_idxs = []
        return omit_idxs
    

    '''
    Claude prompters
    '''

    def _claude_build_message(self,
                              test_sample_prompt,
                              test_role_list,
                              step_idx,
                            #   use_images=False,
                              encoding_cache=None):
        '''
        Given list of strings and roles, build up message and return

        Arg(s):
            test_sample_prompt : list[str]
            test_role_list : list[str]
            step_idx : int

        Returns:
            messages : list[dict]
            system_prompt : str
        '''

        messages, system_prompt = claude_utils.build_messages(
            strings=test_sample_prompt,
            roles=test_role_list,
            use_images=self.use_images,
            encoding_cache=encoding_cache
        )

        # Save the first prompt
        if step_idx == 0:
            save_messages = [{"role": "system", "content": system_prompt}] + messages
            sample_message_save_path = os.path.join(self.save_dir, 'sample_test_payload.json')
            write_file(save_messages, sample_message_save_path)

        return messages, system_prompt
    
    def claude_prompt_single_sample(self, 
                                    step_idx,
                                    sample_idx,
                                    # Building message related
                                    test_sample_prompt,
                                    test_role_list,
                                    test_description,
                                    # high_image_res,
                                    # use_images,
                                    base64_encoding_cache,
                                    # Label related
                                    true_test_label,
                                    label_dictionary,
                                    # Subset related
                                    class_subset,
                                    # Anthropic params
                                    n_attempts,
                                    #   client,
                                    temperature,
                                    sleep_buffer):
        '''
        
        '''
        messages, system_prompt = self._claude_build_message(
            step_idx=step_idx,
            test_sample_prompt=test_sample_prompt,
            test_role_list=test_role_list,
            # use_images=use_images,
            # high_image_res=high_image_res,
            encoding_cache=base64_encoding_cache
        )

        assert step_idx == self.counter + self.n_omitted
        # Get masked label
        try: 
            masked_test_label = label_dictionary[true_test_label]
        except:
            masked_test_label = None

        # Skip if not part of class subset
        if class_subset is not None and masked_test_label is None:
            informal_log('\tLabel {} not part of class subset. Skipping'.format(true_test_label), 
                         self.log_path)
            self.n_omitted += 1
            return None
        
        # Log step
        if step_idx % self.log_frequency == 0:
            informal_log('Sample {}/{}: Index {} ({} ({})): {}'.format(
                self.counter + 1, 
                self.n_test, 
                sample_idx, 
                true_test_label, 
                masked_test_label, 
                test_description), self.log_path)
        
        
        if self.no_model:
            prediction = 'N/A'
        else:
            try:
                response = claude_utils.submit_request_multi_tries(
                    messages=messages,
                    system_prompt=system_prompt,
                    model=self.model_name,
                    client=self.client,
                    temperature=temperature,
                    max_tokens=self.max_tokens_response,
                    # Multi-attempt params
                    n_attempts=n_attempts,
                    retry_timeout=30,
                    log_path=self.log_path
                )
            except Exception as e:
                # Prompt filtering error
                if 'filter' in str(e) and 'modify' in str(e):
                    informal_log("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
                        sample_idx, test_sample_prompt), self.log_path
                    )

                    # outputs_dictionary = None
                    omit_idxs = [sample_idx]
                    self.n_omitted += 1
                # Reaching here means a different type of error
                informal_log('{} See log for details.'.format(e), self.log_path)
                return omit_idxs
            # How much to sleep between each sample to avoid going over limits
            time.sleep(sleep_buffer)
            prediction = claude_utils.extract_response(response)

            # Count number of tokens
            self.prompt_sizes.append(claude_utils.count_tokens(response))
            self.costs.append(claude_utils.get_cost(response))

            
        self.raw_responses.append(prediction)
            
        # self.outputs_dictionary[(sample_idx, test_description)] = {
        #     'idx': sample_idx,
        #     'label': masked_test_label,
        #     'prediction': prediction,
        # }
        # self.counter += 1

        self._update_outputs_dictionary(
            sample_idx=sample_idx,
            test_description=test_description,
            masked_test_label=masked_test_label,
            prediction=prediction
        )

        omit_idxs = []
        return omit_idxs
        # If error, response should be a json with 'type': "error". Can use this to check for success or not
        

    def claude_prompt_batched_samples(self,
                                   step_idx,
                                   sample_idxs,
                                   # Building message related
                                   test_sample_prompt,
                                   test_role_list,
                                   high_image_res,
                                   base64_encoding_cache,
                                   test_descriptions,
                                   # Label related
                                   true_test_labels,
                                   label_dictionary,
                                   # Anthropic params
                                   n_attempts,
                                   temperature,
                                   sleep_buffer,
                                   flag_filtered_content):
        
        messages, system_prompt = self._claude_build_message(
            step_idx=step_idx,
            test_sample_prompt=test_sample_prompt,
            test_role_list=test_role_list
        )
        assert step_idx == self.counter // self.n_test_batch, "Incongruency with step_idx ({}), self.counter ({}), and self.n_test_batch ({})".format(step_idx, self.counter, self.n_test_batch)
        print(step_idx, self.n_test_batch, self.counter)
        # Get Masked Labels
        true_test_labels = true_test_labels.to_list()
        masked_test_labels = []
        for true_label in true_test_labels:
            try:
                masked_test_labels.append(label_dictionary[true_label])
            except:
                masked_test_labels.append(None)

        # Logging
        if step_idx % self.log_frequency == 0:
            informal_log("Step {}/{}: Testing sample idxs {}".format(
                step_idx + 1,
                self.n_batches,
                sample_idxs
            ), self.log_path)
            # Log each sample in the batch
            for sample_idx, true_label, masked_label, description in zip(
                sample_idxs, true_test_labels, masked_test_labels, test_descriptions
            ):
                informal_log("Index {} ({} ({})) {}".format(
                    sample_idx,
                    true_label,
                    masked_label,
                    description
                ), self.log_path)
            # This print statement is here for easier looking at the batching outputs
            informal_log("Recap Step {}/{}: Testing sample idxs {}".format(
                step_idx + 1,
                self.n_batches,
                sample_idxs
            ), self.log_path)

        if self.no_model:
            predictions = ['N/A' for _ in range(len(sample_idxs))]
            response_string = None
        else:
            assert type(test_sample_prompt) == list
            try:
                response = claude_utils.submit_request_multi_tries(
                    messages=messages,
                    system_prompt=system_prompt,
                    model=self.model_name,
                    client=self.client,
                    temperature=temperature,
                    max_tokens=self.max_tokens_response,
                    # Multi attempt params
                    n_attempts=n_attempts,
                    retry_timeout=30,
                    log_path=self.log_path
                )
                # response = gpt_utils.submit_request_multi_tries(
                #     n_attempts=n_attempts,
                #         messages=message,
                #         client=self.client,
                #         model=self.model_name,
                #         temperature=temperature,
                #         max_tokens=self.max_tokens_response,
                #         retry_timeout=30,
                #         log_path=self.log_path
                #     )
            except Exception as e:
                # Prompt filtering error
                # if 'filter' in str(e) and 'modify' in str(e):
                informal_log("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
                    sample_idx, test_sample_prompt), self.log_path
                )
                # If flag_filtered_content is set, don't let it cause an exception, treat as if predicted 'content_filtered'
                if flag_filtered_content:
                    outputs_dictionary = {}
                    for sample_idx, description, masked_label in zip(sample_idxs, test_descriptions, masked_test_labels):
                        outputs_dictionary[(sample_idx, description)] = {
                            'idx': sample_idx,
                            'label': masked_label,
                            'prediction': 'content_filtered'
                        }
                    omit_idxs = []
                    return omit_idxs
                omit_idxs = None # TODO: Not sure how to handle this yet--omit all of them?
                # Reaching here means a different type of error
                informal_log('{} See log for details.'.format(e), self.log_path)
                return e
            time.sleep(sleep_buffer)

            # Store prompt sizes and costs so far
            self.prompt_sizes.append(claude_utils.count_tokens(response))
            self.costs.append(claude_utils.get_cost(response))

            # Extract response string
            response_string = claude_utils.extract_response(response)
            predictions = self._gpt_extract_batched_predictions(
                response_string=response_string,
                prompt=test_sample_prompt)
            
            # Add outputs to outputs_dictionary, but only those with descriptions/labels in case batch is cut short
            for sample_idx, description, masked_label, prediction in zip(sample_idxs, test_descriptions, masked_test_labels, predictions):
                self._update_outputs_dictionary(
                    sample_idx=sample_idx,
                    test_description=description,
                    masked_test_label=masked_label,
                    prediction=prediction
                )
 
            omit_idxs = []

        # self.counter += len(test_descriptions)
        self.raw_responses.append(response_string)
            
        return omit_idxs
    # def prompt_single_sample(self,
    #                          **kwargs):
    #     '''
        
    #     Returns:
    #         None : if sample wasn't run due to already being stored
    #         list[int] : sample idxs that should be omitted due to filtering
    #     '''
    #     if self.family_name == 'gpt':
    #         assert self.client is not None, "Need to call Prompter.gpt_authenticate()"
    #         omit_idxs = self._gpt_prompt_single_sample(
    #             **kwargs
    #         )
    #         return omit_idxs
    #     else:
    #         raise ValueError("Single prompting not yet supported for {}".format(self.family_name))
        
    # def prompt_batched_samples(self,
    #                           **kwargs):
    #     '''
        
    #     '''
    #     if self.family_name == 'gpt':
    #         assert self.client is not None, "Need to call Prompter.gpt_authenticate()"
    #         omit_idxs = self._gpt_prompt_batched_samples(
    #             **kwargs
    #         )
    #         return omit_idxs
    #     else:
    #         raise ValueError("Batched prompting not yet supported for {}".format(self.family_name))
        
    