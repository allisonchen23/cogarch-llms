import sys

sys.path.insert(0, 'src')
from utils import data_utils

def test_replace_or_drop_word():
    word = 'clownfish'
    description = 'okinawa, japan, scuba, clown fish food, 2008, ocean, diving, anemone, underwater'
    mask_string = '[OMIT]'

    data_utils._replace_or_drop_word(
        word=word,
        description=description,
        mask_string=mask_string
    )

test_replace_or_drop_word()