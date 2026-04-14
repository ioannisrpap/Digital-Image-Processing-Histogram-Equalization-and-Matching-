from PIL import Image
import numpy as np

filename="input_img.jpg"
img=Image.open(fp=filename)
bw_img=img.convert("L")
img_array=np.array(bw_img).astype(float)/255.0    

def apply_hist_modification_transform(img_array: np.ndarray, modification_transform: dict) -> np.ndarray:
    new_img = np.zeros_like(img_array)      #create the new img with no-content=0 but with the same shape as the original img 
    
    for i in range(img_array.shape[0]):         
        for j in range(img_array.shape[1]):  
            value = img_array[i, j]                        #run through original img's cells
            new_img[i, j] = modification_transform.get(value,value)  #If the matching is in the dict then its replaced,
                                                                    #if not it keeps the old value (but we will make sure that hist has an outputfor each input )
    return new_img
