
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
    # class_names = []
    
    # for item in col:
    #     if extraction_fn is None:
    #         class_names.append(item)
    #     else:
    #         class_names.append(extraction_fn(item))
    
    # return class_names
