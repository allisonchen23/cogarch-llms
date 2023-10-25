import sys

sys.path.insert(0, 'src')
import utils.gpt_utils as gpt_utils
from gpt_few_shot import _get_labels

def test_submit_request_multi_tries():
    n_attempts = 1
    model = 'gpt-3.5-turbo'
    message = 'hi'
    sleep_buffer = 21
    # Valid request
    print("Testing valid message...", end='')
    messages = gpt_utils.build_messages([message])
    gpt_utils.submit_request_multi_tries(
            n_attempts=n_attempts,
            sleep_buffer=sleep_buffer,
            messages=messages,
            model=model
        )
    print("success!")
    # Handling invalid requests
    print("Testing invalid message...", end='')
    try:
        gpt_utils.submit_request_multi_tries(
            n_attempts=n_attempts,
            sleep_buffer=sleep_buffer,
            messages=message,
            model=model
        )
        print("failed to catch errors")
    except:
        print("success!")

def test_azure_auth():
    azure = True
    gpt_utils.authenticate(azure)

    messages = gpt_utils.build_messages(['this is a test'])
    model = 'gpt-35-allison'
    responses = []
    for i in range(5):
        responses.append(gpt_utils.submit_request_multi_tries(
            n_attempts=1,
            sleep_buffer=1,
            messages=messages,
            model=model,
            azure=azure
        ))
    print(responses)

def test_get_labels():
    classes = ['apple', 'banana', 'carrot']
    # Test 0: None
    labels = _get_labels(
        unique_class_names=classes,
        mask_class_mode=[]
    )
    assert labels == classes

    # Test 1: Numeric
    labels = _get_labels(
        unique_class_names=classes,
        mask_class_mode=['numeric']
    )
    assert labels == ['0', '1', '2']

    # Test 2: lowercase
    labels = _get_labels(
        unique_class_names=classes,
        mask_class_mode=['alpha_lower']
    )
    assert labels == ['a', 'b', 'c']

    # Test 3: uppercase
    labels = _get_labels(
        unique_class_names=classes,
        mask_class_mode=['alpha_upper']
    )
    assert labels == ['A', 'B', 'C']

    # Test 4: custom
    custom_labels = ['qwer', 'asdf', 'zxv']
    labels = _get_labels(
        unique_class_names=classes,
        mask_class_mode=custom_labels
    )
    assert labels == custom_labels

    # Test 5: error
    custom_labels = ['qwer', 'zxv']
    try:
        labels = _get_labels(
            unique_class_names=classes,
            mask_class_mode=custom_labels
        )
        print("Failed error case")
    except:
        pass


if __name__ == '__main__':
    # test_submit_request_multi_tries()
    # test_azure_auth()
    test_get_labels()