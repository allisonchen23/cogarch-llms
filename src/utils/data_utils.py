
def get_class_names(df,
                    column_name,
                    extraction_fn=None,
                    return_unique=True):
    # col = df[column_name].to_list()
    if extraction_fn is None:
        class_names = df[column_name]
    else:
        class_names = df[column_name].map(extraction_fn)
    if return_unique:
        return class_names, sorted(list(set(class_names)))
    else:
        return class_names

def string_to_list(str,
                   delim=', '):
    '''
    Given a string separated by delim, return list version with all lowercase and bookended whitespaces removed

    Arg(s):
        str : string
        delim: string

    Returns
    '''
    l = str.split(delim)
    l = [s.lower().strip() for s in l]
    return l

def list_to_string(l,
                   delim=', '):
    return delim.join(l)

def remove_word(word_list,
                word,
                exact_match=True):
    '''
    Remove all instances of word from word_list

    Arg(s):
        word_list : list[str]
        word : str

    Returns:
        list[str]
    '''
    cleaned_word_list = []
    for w in word_list:
        if exact_match and word != w:
            cleaned_word_list.append(w)
        elif not exact_match and word not in w:
            cleaned_word_list.append(w)
    return cleaned_word_list

def remove_tags(tags,
                remove_tags,
                delim=', ',
                ignores=['and', 'or', 'of'],
                exact_match=True):
    '''
    Remove tags from a list

    Arg(s):
        tags : str
            string of tags
        remove_tags : list[str]
            list of tags to remove from tags string

    Returns:
        str
    
    '''
    tag_list = string_to_list(tags, delim=delim)
    for tag in remove_tags:

        # Ignore the words that are in ignores
        if tag in ignores:
            continue
        tag_list = remove_word(
            word_list=tag_list,
            word=tag,
            exact_match=exact_match)
    return list_to_string(tag_list, delim=delim)