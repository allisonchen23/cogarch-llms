
def get_class_names(df,
                    column_name,
                    extraction_fn=None):
    col = df[column_name].to_list()
    class_names = []
    
    for item in col:
        if extraction_fn is None:
            class_names.append(item)
        else:
            class_names.append(extraction_fn(item))
    
    return class_names
