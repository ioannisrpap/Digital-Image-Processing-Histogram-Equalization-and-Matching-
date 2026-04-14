import numpy as np

def calculate_hist_of_img(img_array: np.ndarray, return_normalized: bool) -> dict:
    hist = {}                             #create an empty dict to represent the hist of the img 
    unique_values, counts = np.unique(img_array, return_counts=True)   #creates an array with unique values and each's one count
    samples = img_array.size        #calculate total pixels=samples
    
    for unique_value, count in zip(unique_values, counts):   #zip is like a combination with no need to make a standard array
        if return_normalized==True: 
            hist[unique_value] = count / samples  #I normalize it by dividing with total pixels=total samples
        else:
            hist[unique_value] = count  #keep it as it is
    return hist

