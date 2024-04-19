from fastchat.model import get_conversation_template
import numpy as np
import os, sys
from constants import FAMILY_MAP

class PromptEngineer():
    def __init__(self, 
                 model_name,
                 use_images,
                 # Training data related
                 k,
                 shuffle_class_list_seed,
                 # Test data related
                 n_test,
                 n_test_batch):
                
        self.model_name = model_name
        self.use_images = use_images
        self.k = k
        self.shuffle_class_list_seed = shuffle_class_list_seed
        self.n_test = n_test
        self.n_test_batch = n_test_batch

        assert model_name in FAMILY_MAP.keys()
        self.model_family = FAMILY_MAP[self.model_name]

    '''
    Shared helpers
    '''
    def _make_text_train_samples(self,
                                 train_samples_df,
                                 class_name_column,
                                 text_column, 
                                 label_dictionary,
                                 description_template,
                                 response_template):
        '''
        Helper function that takes the training samples dataframe and outputs list of strings and roles

        Arg(s):

        Returns: 
            strings, roles : list[str], list[str]
        '''

        if response_template is None:
            response_template = "{}"
        strings = []
        roles = []
        for _, row in train_samples_df.iterrows():
            # description = 'Description: {}'.format(row[text_column])
            description = description_template.format(row[text_column])
            
            strings.append(description)
            roles.append('user')
            # Add the (masked) class label
            class_name = row[class_name_column]
            response = response_template.format(label_dictionary[class_name])
            strings.append(response)
            roles.append('assistant')

        return strings, roles
    '''
    GPT prompt functions
    '''
    def _make_gpt_instructions_text(self,
                                n_classes,
                                class_list,
                                label_dictionary,
                                train_samples_df,
                                class_name_column,
                                do_mask_label_in_description):
        if not self.use_images:
            instructions = 'You will be shown text descriptions corresponding to images of one of the following {} categories: {}. '.format(
                n_classes, class_list)
            if do_mask_label_in_description:
                instructions += "Instances of the true category label in the description will be replaced with '[OMIT]'. "
            if self.n_test_batch is not None:
                instructions += "When given new descriptions, respond with only the most probable class label for each description exactly as it appeared in the list above. Each description will be numbered and your response should be formatted by the description's number, followed by a colon and space, then your response. Answer in order of the descriptions provided and separate responses by a new line. "
            else:
                instructions += "When given a description, respond with only the most probable category label exactly as it appeared in the list above. "
            instructions += "If you are unsure, output the word 'None'."
        else:
            if self.k == 0:
            # if self.use_images:
                instructions = 'You will be shown images from one of the following {} categories: {}. '.format(
                    n_classes, class_list)
                if self.n_test_batch is not None:
                    instructions += "When given new images, respond with only the most probable class label for each image exactly as it appeared in the list above. Each image will be numbered and your response should be formatted by the image's number, followed by a colon and space, then your response. Answer in order of the images provided and separate responses by a new line. "
                else:
                    instructions += "When given an image, respond with only the most probable category label exactly as it appeared in the list above. "
            # else:
            #     instructions = 'You will be shown text descriptions corresponding to images of one of the following {} categories: {}. '.format(
            #         n_classes, class_list)
            #     if do_mask_label_in_description:
            #         instructions += "Instances of the true category label in the description will be replaced with '[OMIT]'. "
            #     if self.n_test_batch is not None:
            #         instructions += "When given new descriptions, respond with only the most probable class label for each description exactly as it appeared in the list above. Each description will be numbered and your response should be formatted by the description's number, followed by a colon and space, then your response. Answer in order of the descriptions provided and separate responses by a new line. "
            #     else:
            #         instructions += "When given a description, respond with only the most probable category label exactly as it appeared in the list above. "
            
            # instructions += "If you are unsure, output the word 'None'."
            elif self.k > 0:
                # Assert same number of samples per class
                for class_name in label_dictionary.keys():
                    n_rows = len(train_samples_df[train_samples_df[class_name_column] == class_name])
                    if n_rows != self.k:
                        raise AssertionError("Class {} has {} rows. Expected {}".format(class_name, n_rows, self.k))

                # Build instructions
                if self.use_images:
                    instructions = 'You will be shown images and their correct class labels in one of the following {} categories: {}. '.format(
                        n_classes, class_list) 
                    if self.n_test_batch is None:
                        instructions += 'When presented with a new image, predict the most probable category label exactly as it appeared in the list above. '
                    else:
                        instructions += "Images will be numbered and separated by new lines. When given a set of new images, respond with only the most probable class label for each image, numbering the responses and separating them by a new line. Write the appropriate class label exactly how it appears in the list above. "
            # else:
            #     instructions = 'You will be shown text descriptions corresponding to images of one of the following {} categories: {}. '.format(
            #         n_classes, class_list)
            #     if do_mask_label_in_description:
            #         instructions += "Instances of the true category label in the description will be replaced with '[OMIT]'. "
            #     if self.n_test_batch is not None:
            #         instructions += "When given new descriptions, respond with only the most probable class label for each description exactly as it appeared in the list above. Each description will be numbered and your response should be formatted by the description's number, followed by a colon and space, then your response. Answer in order of the descriptions provided and separate responses by a new line. "
            #     else:
            #         instructions += "When given a description, respond with only the most probable category label exactly as it appeared in the list above. "
                
            # instructions += "If you are unsure, output the word 'None' in place of the category name."
    
        return instructions
    
    def _make_gpt_training_samples(self,
                                   train_samples_df,
                                   class_name_column,
                                   text_column,
                                   label_dictionary,
                                   description_template,
                                   response_template):
        '''
        
        Returns:
            strings : list[str]
            roles : list[str]
        '''
        n_train_samples = len(train_samples_df)
        strings = []
        roles = []
        if self.k > 0:
            
            # Add training samples (in order that they are in train_samples_df). If shuffling desired, done outside this function
            if self.n_test_batch is None:
                '''
                Add each sample and label in training as separate texts
                '''
                if self.use_images:
                    for _, row in train_samples_df.iterrows():
                        filename = row['filename']
                        class_name = row[class_name_column]
                        description = [
                            'Image: ',
                            filename
                        ]
                        strings.append(description)
                        roles.append('user')

                        strings.append(label_dictionary[class_name])
                        roles.append('assistant')
                else:
                    
                    
                    strings, roles = self._make_text_train_samples(
                        train_samples_df=train_samples_df,
                        class_name_column=class_name_column,
                        text_column=text_column,
                        label_dictionary=label_dictionary,
                        description_template=description_template,
                        response_template=response_template
                    )
            else:  # batching
                '''
                Put all descriptions in one string and all labels in one string
                '''
                if self.use_images:
                    train_descriptions = [] # list[str]
                    train_labels_string = ''
                    for sample_count, (_, row) in enumerate(train_samples_df.iterrows()):
                        filename = row['filename']
                        description = [
                            '{}: '.format(sample_count + 1),
                            filename
                        ]
                        class_name = '{}: {}'.format(
                            sample_count + 1,
                            row[class_name_column])

                        train_descriptions += description
                        train_labels_string += class_name 
                        # If not the last sample, separate entries by new lines
                        if sample_count < n_train_samples - 1:
                            train_labels_string += '\n'

                    strings += [train_descriptions, train_labels_string]
                    roles += ['user', 'assistant']
                else:
                    train_descriptions_string = ''
                    train_labels_string = ''
                    for sample_count, (_, row) in enumerate(train_samples_df.iterrows()):
                        description = '{}: {}'.format(sample_count + 1, row[text_column])
                        class_name = '{}: {}'.format(
                            sample_count + 1,
                            row[class_name_column])

                        train_descriptions_string += description
                        train_labels_string += class_name 
                        # If not the last sample, separate entries by new lines
                        if sample_count < n_train_samples - 1:
                            train_descriptions_string += '\n'
                            train_labels_string += '\n'
                    strings += [train_descriptions_string, train_labels_string]
                    roles += ['user', 'assistant']
        return strings, roles

    def _make_gpt_test_prompts(self,
                               train_strings,
                               train_roles,
                               n_training,
                               test_samples_df,
                               text_column,
                               description_template,
                               index_col_name='index'):
        test_role = 'user'

        test_prompts = []
        test_roless = []
        test_sample_idxss = []
        if self.n_test_batch is None:
            for _, test_sample in test_samples_df.iterrows():

                if self.use_images:
                    filename = test_sample['filename']
                    test_prompt = train_strings + [[
                        'Image: ', filename
                    ]]
                else:
                    test_prompt = train_strings + [
                        description_template.format(test_sample[text_column])
                        ]
                
                test_roles = train_roles + [test_role]
                # Append to list of prompts per test sample
                test_prompts.append(test_prompt)
                test_roless.append(test_roles)
                test_sample_idxss.append(test_sample[index_col_name])
        else:
            # Calculate number of batches
            n_batches = self.n_test // self.n_test_batch
            if self.n_test % self.n_test_batch != 0:
                n_batches += 1

            for batch_idx in range(n_batches):
                start_idx = batch_idx * self.n_test_batch
                end_idx = start_idx + self.n_test_batch
                batch_rows = test_samples_df.iloc[start_idx:end_idx]
                # Get descriptions, prepend the testing number to the front in same format as training

                if self.use_images:
                    test_filenames = batch_rows['filename'].to_list()
                    test_string = []
                    for i, filename in enumerate(test_filenames):
                        test_string.append('{}: '.format(n_training + i + 1))
                        test_string.append(filename)
                else:
                    test_strings = batch_rows[text_column].to_list()
                    test_strings = ['{}: {}'.format(n_training + i + 1, string) for i, string in enumerate(test_strings)]

                    # Concatenate using new lines
                    test_string = '\n'.join(test_strings)
                
                batch_prompt = train_strings + [test_string]
                test_prompts.append(batch_prompt)

                # Get roles
                batch_roles = train_roles + [test_role]
                test_roless.append(batch_roles)

                # Get sample idxs
                batch_sample_idxs = batch_rows[index_col_name].to_list()
                test_sample_idxss.append(batch_sample_idxs)
        return test_prompts, test_roless, test_sample_idxss

    def _make_llama_instructions_text(self,
                                      n_classes,
                                      class_list,
                                    #   label_dictionary,
                                    #   train_samples_df,
                                    #   class_name_column,
                                      do_mask_label_in_description,
                                    #   query_mode,
                                      prompt_response=False):
        # if self.k == 0:
        if self.use_images:
            instructions = 'You will be shown images of one of the following {} categories: {}. '.format(
                n_classes, class_list)
            if self.n_test_batch is not None:
                raise ValueError("Batching with LLaVA not yet supported")
                
            else:
                instructions += "When given a new image, respond with the most probable category label exactly as it appeared in the list above. "
                if not prompt_response: 
                    instructions += "Do not include additional text. "
        else:
            instructions = 'You will be shown text descriptions corresponding to images of one of the following {} categories: {}. '.format(
                n_classes, class_list)
            if do_mask_label_in_description:
                instructions += "Instances of the true class name in the description will be replaced with '[OMIT]'. "
                # instructions += "Instances of the true category name in the description will be replaced with '[OMIT]'. "
            if self.n_test_batch is not None:
                instructions += "When given new descriptions, respond with only the most probable category label for each description exactly as it appeared in the list above. Each description will be numbered and your response should be formatted by the description's number, followed by a colon and space, then your response. Answer in order of the descriptions provided and separate responses by a new line. Do not include additional text. "
            else:
                instructions += "When given a description, respond with the most probable category label exactly as it appeared in the list above. "
                if not prompt_response: 
                    instructions += "Do not include additional text. "
        
        return instructions
    
    def _make_llama_training_samples(self,
                                     train_samples_df,
                                     class_name_column,
                                     text_column,
                                     label_dictionary,
                                     description_template,
                                     response_template,
                                    #  prompt_response=False
                                     ):
        '''
        Create conversation for training examples

        Arg(s):

        Returns:
            strings : list[str]
            roles : list[str]
        '''
        # conv = get_conversation_template(self.model_name)
        strings = []
        roles = []
        if self.n_test_batch is None:
            if self.use_images:
                raise ValueError("Images not yet supported with LLaMA family")
            else:
                # description_template = "What is the category label for this description: '{}'?"
                # if prompt_response:
                #     response_template = "The most likely category label is {}"
                # else:
                #     response_template = None
                strings, roles = self._make_text_train_samples(
                    train_samples_df=train_samples_df,
                    class_name_column=class_name_column,
                    text_column=text_column,
                    label_dictionary=label_dictionary,
                    description_template=description_template,
                    response_template=response_template)
        else:
            raise ValueError("Batching for k-shot not yet supported for LLaMA")

        return strings, roles
    
    def _make_llama_test_prompts(self,
                               train_strings,
                               train_roles,
                            #    n_training,
                               test_samples_df,
                               text_column,
                               query_mode,
                               description_template,
                               response_template,
                               index_col_name
                            #    prompt_response=False
                               ):
                            #    class_list=None):
        '''

        Returns:
            test_prompts : list[list[str]]
            test_roles : list[list[str]]
            test_sample_idxss : list[int]
        '''
        # test_role = 'user'

        test_prompts = []
        test_roless = []
        test_sample_idxss = []
        if self.n_test_batch is None:
            for _, test_sample in test_samples_df.iterrows():

                if self.use_images:
                    filename = test_sample['filename']
                    test_prompt = train_strings + [
                        [description_template, filename],
                        response_template.replace('{}', '') if type(response_template) == str else ""
                    ]
                    # filename = test_sample['filename']
                    # test_prompt = train_strings + [[
                    #     'Image: ', filename
                    # ]]
                else:
                    if query_mode == 'probability':
                        # test_prompt = train_strings + [
                        #     "What is the category label for this description: '{}'?".format(test_sample[text_column]), 
                        #     "The most likely category label is " if prompt_response else "" 
                        # ]
                        test_prompt = train_strings + [
                            description_template.format(test_sample[text_column]),
                            response_template.replace('{}', '') if type(response_template) == str else ""
                        ]
                    else:  # prompt
                        # test_prompt = train_strings + [
                        #     # "What is the category of '{}'?".format(test_sample[text_column]),
                        #     "What is the category label for this description: '{}'?".format(test_sample[text_column]), # Row 9 prompt
                        #     # "The most probable category is" if prompt_response else None
                        #     "The most likely category label is " if prompt_response else None # Row 9 prompt
                        #     ]
                        test_prompt = train_strings + [
                            description_template.format(test_sample[text_column]),
                            response_template.replace('{}', '') if type(response_template) == str else None
                        ]
                        # test_prompt = train_strings + ["Description: {}".format(test_sample[text_column])] # Does worse than asking
                
                test_roles = train_roles + ['user', 'assistant']
                # Append to list of prompts per test sample
                test_prompts.append(test_prompt)
                test_roless.append(test_roles)
                test_sample_idxss.append(test_sample[index_col_name])
        else:
            raise ValueError("Batches not yet supported with LLaMA")
        return test_prompts, test_roless, test_sample_idxss

    '''
    Mistral prompt making
    '''

    def _make_mistral_instructions_text(self,
                                        n_classes,
                                        class_list,
                                    #   label_dictionary,
                                    #   train_samples_df,
                                    #   class_name_column,
                                        do_mask_label_in_description,
                                    #   query_mode,
                                        prompt_response=False):
        # if self.k == 0:
        if self.use_images:
            raise ValueError("Images with Mistral not yet supported")
        else:
            instructions = 'You will be shown text descriptions corresponding to images of one of the following {} categories: {}. '.format(
                n_classes, class_list)
            if do_mask_label_in_description:
                instructions += "Instances of the true category label in the description will be replaced with '[OMIT]'. "
            if self.n_test_batch is not None:
                instructions += "When given new descriptions, respond with only the most probable category label for each description exactly as it appeared in the list above. Each description will be numbered and your response should be formatted by the description's number, followed by a colon and space, then your response. Answer in order of the descriptions provided and separate responses by a new line. Do not include additional text. "
            else:
                instructions += "When given a description, respond with the only most probable category label exactly as it appeared in the list above. "
                if not prompt_response: 
                    instructions += "Do not include an explanation or additional text."
        
        return instructions
    
    def _make_mistral_training_samples(self,
                                     train_samples_df,
                                     class_name_column,
                                     text_column,
                                     label_dictionary,
                                     description_template,
                                     response_template,
                                    #  prompt_response=False
                                     ):
        '''
        Create conversation for training examples

        Arg(s):

        Returns:
            strings : list[str]
            roles : list[str]
        '''
        strings = []
        roles = []
        if self.n_test_batch is None:
            if self.use_images:
                raise ValueError("Images not yet supported with LLaMA family")
            else:
                strings, roles = self._make_text_train_samples(
                    train_samples_df=train_samples_df,
                    class_name_column=class_name_column,
                    text_column=text_column,
                    label_dictionary=label_dictionary,
                    description_template=description_template,
                    response_template=response_template)
        else:
            raise ValueError("Batching for k-shot not yet supported for LLaMA")

        return strings, roles
    
    def _make_mistral_test_prompts(self,
                               train_strings,
                               train_roles,
                            #    n_training,
                               test_samples_df,
                               text_column,
                               query_mode,
                               description_template,
                               response_template,
                               index_col_name='index',
                            #    prompt_response=False
                               ):
                            #    class_list=None):
        '''

        Returns:
            test_prompts : list[list[str]]
            test_roles : list[list[str]]
            test_sample_idxss : list[int]
        '''
        # test_role = 'user'

        test_prompts = []
        test_roless = []
        test_sample_idxss = []
        if self.n_test_batch is None:
            for _, test_sample in test_samples_df.iterrows():

                if self.use_images:
                    raise ValueError("Images not yet supported with LLaMA family")
                    # filename = test_sample['filename']
                    # test_prompt = train_strings + [[
                    #     'Image: ', filename
                    # ]]
                else:
                    if query_mode == 'probability':
                        # test_prompt = train_strings + [
                        #     "What is the category label for this description: '{}'?".format(test_sample[text_column]), 
                        #     "The most likely category label is " if prompt_response else "" 
                        # ]
                        test_prompt = train_strings + [
                            description_template.format(test_sample[text_column]),
                            response_template.replace('{}', '') if type(response_template) == str else ""
                        ]
                    else:
                        # test_prompt = train_strings + [
                        #     # "What is the category of '{}'?".format(test_sample[text_column]),
                        #     "What is the category label for this description: '{}'?".format(test_sample[text_column]), # Row 9 prompt
                        #     # "The most probable category is" if prompt_response else None
                        #     "The most likely category label is " if prompt_response else None # Row 9 prompt
                        #     ]
                        test_prompt = train_strings + [
                            description_template.format(test_sample[text_column]),
                            response_template.replace('{}', '') if type(response_template) == str else None
                        ]
                        # test_prompt = train_strings + ["Description: {}".format(test_sample[text_column])] # Does worse than asking
                
                test_roles = train_roles + ['user', 'assistant']
                # Append to list of prompts per test sample
                test_prompts.append(test_prompt)
                test_roless.append(test_roles)
                test_sample_idxss.append(test_sample[index_col_name])
        else:
            raise ValueError("Batches not yet supported with LLaMA")
        return test_prompts, test_roless, test_sample_idxss

    def make_prompts(self,
                    label_dictionary,
                    train_samples_df,
                    test_samples_df,
                    class_name_column,
                    text_column,
                    do_mask_label_in_description,
                    query_mode,
                    index_col_name='index',
                    prompt_response=False):
        
        n_classes = len(label_dictionary)
        n_training = len(train_samples_df)

        class_list = list(label_dictionary.values())
        if type(self.shuffle_class_list_seed) == int:
            if self.shuffle_class_list_seed < 0:
                rng = np.random.RandomState(None)
            else:
                rng = np.random.RandomState(self.shuffle_class_list_seed)
            rng.shuffle(class_list)

        # Make prompt format depending on model type
        if self.model_family == 'gpt' or self.model_family == 'claude':
            instructions_text = self._make_gpt_instructions_text(
                n_classes=n_classes,
                class_list=class_list,
                label_dictionary=label_dictionary,
                train_samples_df=train_samples_df,
                class_name_column=class_name_column,
                do_mask_label_in_description=do_mask_label_in_description
            )

            strings = [instructions_text]
            roles = ['system']
            
            # Templates for description and responses
            description_template = 'Description: {}'
            response_template = '{}'
            # Add training samples
            train_sample_strings, train_sample_roles = self._make_gpt_training_samples(
                train_samples_df=train_samples_df,
                class_name_column=class_name_column,
                text_column=text_column,
                label_dictionary=label_dictionary,
                description_template=description_template,
                response_template=response_template
            )
            strings += train_sample_strings
            roles += train_sample_roles

            test_prompts, test_roless, test_sample_idxss = self._make_gpt_test_prompts(
                train_strings=strings,
                train_roles=roles,
                n_training=n_training,
                test_samples_df=test_samples_df,
                text_column=text_column,
                description_template=description_template,
                index_col_name=index_col_name
            )
        elif self.model_family == 'llama':
            instructions_text = self._make_llama_instructions_text(
                n_classes=n_classes,
                class_list=class_list,
                # label_dictionary=label_dictionary,
                # train_samples_df=train_samples_df,
                # class_name_column=class_name_column,
                do_mask_label_in_description=do_mask_label_in_description,
                # query_mode=query_mode,
                prompt_response=prompt_response
            )
            strings = [instructions_text]
            roles = ['system']

            # Description and response templates
            if self.use_images:
                description_template = "What is the category label for this image?"
            else:
                description_template = "What is the category label for this description: '{}'?"
            if prompt_response:
                response_template = "The most likely category label is {}"
            else:
                response_template = None
            if self.k > 0:
                train_sample_strings, train_sample_roles = self._make_llama_training_samples(
                    train_samples_df=train_samples_df,
                    class_name_column=class_name_column,
                    text_column=text_column,
                    label_dictionary=label_dictionary,
                    description_template=description_template,
                    response_template=response_template
                )
                strings += train_sample_strings
                roles += train_sample_roles
            # train_prompt = instructions_text + train_sample_string

            test_prompts, test_roless, test_sample_idxss = self._make_llama_test_prompts(
                train_strings=strings, 
                train_roles=roles,
                # n_training=n_training,
                test_samples_df=test_samples_df,
                text_column=text_column,
                # prompt_response=prompt_response,
                description_template=description_template,
                response_template=response_template,
                query_mode=query_mode,
                index_col_name=index_col_name)
        elif self.model_family == 'mistral':
            instructions_text = self._make_mistral_instructions_text(
                n_classes=n_classes,
                class_list=class_list,
                # label_dictionary=label_dictionary,
                # train_samples_df=train_samples_df,
                # class_name_column=class_name_column,
                do_mask_label_in_description=do_mask_label_in_description,
                # query_mode=query_mode,
                prompt_response=prompt_response
            )
            strings = [instructions_text]
            roles = ['system']

            # Description and response templates
            description_template = "What is the category label for this description: '{}'?"
            if prompt_response:
                response_template = "The most likely category label is {}"
            else:
                response_template = None

            if self.k > 0:
                train_sample_strings, train_sample_roles = self._make_mistral_training_samples(
                    train_samples_df=train_samples_df,
                    class_name_column=class_name_column,
                    text_column=text_column,
                    label_dictionary=label_dictionary,
                    description_template=description_template,
                    response_template=response_template
                )
                strings += train_sample_strings
                roles += train_sample_roles
            # train_prompt = instructions_text + train_sample_string

            test_prompts, test_roless, test_sample_idxss = self._make_mistral_test_prompts(
                train_strings=strings, 
                train_roles=roles,
                test_samples_df=test_samples_df,
                text_column=text_column,
                # prompt_response=prompt_response,
                description_template=description_template,
                response_template=response_template,
                query_mode=query_mode,
                index_col_name=index_col_name)
        else:
            raise ValueError("Model family {} not yet supported".format(self.model_family))
        return test_prompts, test_roless, test_sample_idxss
            


     