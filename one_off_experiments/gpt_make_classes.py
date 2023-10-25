import sys
sys.path.insert(0, 'src')

from utils import gpt_utils

descriptions_dict = {
    'animal': [
        'snake, green, slither, scaly, dangerous, fast, stealth, fangs, trees, hunter, cold-blooded, constrictor',
        'gorilla, black, chimpanzee, old, large, dangerous, primate, great ape, africa, african, omnivore, smart',
        'large, hairy, mammal, llama, long-necked, woolly'
    ],
    'furniture': [
        'side table, wood, end table',
        'table, black, crescent-shaped, dining room set, dining table and chairs',
        'dining chair, chair, gray, brown legs'
    ],
    'vegetable': [
        'roots, ginger root, fresh ginger',
        'seaweed, bulbs',
        'cabbage, green, leafy vegetable'
    ]
}
gpt_model = 'gpt-4'
gpt_utils.authenticate(azure=True)

system_prompt = 'You will be given text descriptions of three objects of some category. Come up with a name for the category.\n'
responses = []
for category, descriptions in descriptions_dict.items():
    prompt = [system_prompt]
    user_prompt = ''
    for description in descriptions:
        user_prompt += 'Description: {}.\n'.format(description)
    user_prompt += 'Category: '
    prompt.append(user_prompt)
    # print(prompt)
    roles = ['system', 'user']
    
    messages = gpt_utils.build_messages(
        strings=prompt,
        gpt_model=gpt_model,
        roles=roles)
    
    response = gpt_utils.submit_request_multi_tries(
        n_attempts=3,
        messages=messages,
        sleep_buffer=3,
        model=gpt_model)
    
    response_str = gpt_utils.get_response_strings(
        response,
        gpt_model=gpt_model)
    print(response_str)
    responses.append(response_str)
    
print(responses)