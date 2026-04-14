from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from typing import Dict 

filename1 = "input_img.jpg"
img1 = Image.open(filename1)
bw_img1 = img1.convert("L")
img_array = np.array(bw_img1).astype(float) / 255.0

filename2 = "ref_img.jpg"
img2 = Image.open(filename2)
bw_img2 = img2.convert("L")
img_reference = np.array(bw_img2).astype(float) / 255.0
#-------------------------------------------------------------------------------------------------------------------------------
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

#---------------------------------------------------------------------------------------------------------------------------
def apply_hist_modification_transform(img_array: np.ndarray, modification_transform: dict) -> np.ndarray:
    new_img = np.zeros_like(img_array)      #create the new img with no-content=0 but with the same shape as the original img 
    
    for i in range(img_array.shape[0]):         
        for j in range(img_array.shape[1]):  
            value = img_array[i, j]                        #run through original img's cells
            new_img[i, j] = modification_transform.get(value,value)  #If the matching is in the dict then its replaced,
                                                                    #if not it keeps the old value (but we will make sure that hist has an outputfor each input )
    return new_img

#  Greedy Version
def greedy(source_hist, target_hist):
    source_sorted = deque(sorted(source_hist.items()))     #Deque was needed bcs without it the program took too long to pop and work with all the values
    target_sorted = sorted(target_hist.items())           #I also sort the hists bcs the hist created before is based on what unique value
                                            #showed up first and not about any ascending order
    matching = {}  #create the hist that will match the one hist values with another 
    for target_value, target_freq in target_sorted:
        sum_freq = 0                 #a counter of how much the sum has been /criterion of stopping 
        assigned_values = []         #the values i have matched for each g value 

       #I will use while in order to pass the extra value and then stop ,because i search for the j that will 'just surpass' the limit 
       
        while source_sorted and sum_freq < target_freq:      #I want the source_sorted to not be empty and also the sum to be smaller than the 
            value, freq = source_sorted.popleft()   #start popping from left (aka small values of f)
            assigned_values.append(value)           #add that value to the assigned list
            sum_freq += freq                        #refresh the sum of freqs

        for val in assigned_values:
            matching[val] = target_value  #make the matching dictionary for each g value 

    return matching 



# NON-GREEDY Approach
def non_greedy(source_hist, target_hist):
    source_sorted = deque(sorted(source_hist.items()))        #repeat the same procedure as before 
    target_sorted = sorted(target_hist.items())  
    matching = {}

    for target_value, target_freq in target_sorted:
        sum_freq = 0
        assigned_values = []

        if source_sorted:
            value, freq = source_sorted.popleft()
            assigned_values.append(value)
            sum_freq += freq  

        while source_sorted:                            #in the non-greedy approach i always check the needed_freq(=deficiency in notes)
            needed_freq = target_freq - sum_freq            
            next_value, next_freq = source_sorted[0]     #I set the next value for which i will make the 'test' to see whether it passes

            if needed_freq >= next_freq / 2:              #criterion in notes 
                assigned_values.append(next_value)        #if that criterion is matched then i repeat the same procedure
                sum_freq += next_freq                     #of calculating the sum, adding the value to assigned list and removing from old one
                source_sorted.popleft()
            else:                                         #if the criterion isnt matched this f value will go to the later g's so i break out of the loop
                break  

        if not assigned_values:
            if source_sorted:  
                first_value = source_sorted.popleft()[0]    #if no value passed the criterion , I just give it one value 
                assigned_values.append(first_value)        #(because the notes said that the first one automatically matches)


        for val in assigned_values:
            matching[val] = target_value                  #make the matching hist

    return matching



# Post-Noise Approach
def calc_d(source_hist):
    f_levels = sorted(source_hist.keys())      
    return (f_levels[-1] - f_levels[0]) / (len(f_levels) - 1)   #Take the difference of last-first and divide it by the number of 'levels'
                                                                #In notes it was stated that for this exercise the d is constant and doesnt 
                                                                #change through the samples so we can just calculate it for 2 the range and divide it
                                                                #by the length of the levels

def apply_random_noise(img_array: np.ndarray, d):
    noise = np.random.uniform(-d/2, d/2, size=img_array.shape)  #create a copy of the img with same shape but with random values taken by the uniform sampling in[-d/2,d/2]
    noise_img = img_array + noise         #add the noise to the original img and create the new img 
    return noise_img


# Make the desired/target histogram uniform
def generate_uniform_hist(img_array):
    levels = len(np.unique(img_array))   #find how many 'unique' levels i have (levels!=samples)
    uniform = {val: 1/levels for val in np.unique(img_array)}  #make it uniform
    return uniform

def perform_hist_eq(
    img_array: np.ndarray,
    mode: str
) -> np.ndarray:
    source_hist = calculate_hist_of_img(img_array, return_normalized=True)  #calculate input histogram
    uniform = generate_uniform_hist(img_array) #the desired balanced histogram
#I repeat the same process but with the target histogram being the uniform one 
    if mode == "greedy":
        mapping = greedy(source_hist, uniform)
    elif mode == "non-greedy":
        mapping = non_greedy(source_hist, uniform)
    elif mode == "post-disturbance":
        d = calc_d(source_hist)
        noisy_img = apply_random_noise(img_array, d)
        noisy_hist = calculate_hist_of_img(noisy_img, return_normalized=True)
        mapping = greedy(noisy_hist, uniform)
        return apply_hist_modification_transform(noisy_img, mapping)

    return apply_hist_modification_transform(img_array, mapping)


#Testingg
greedy_img = perform_hist_eq(img_array, mode="greedy")
non_greedy_img = perform_hist_eq(img_array, mode="non-greedy")
post_disturbance_img = perform_hist_eq(img_array, mode="post-disturbance")


def plot_histogram(img_array, ax, title):
    hist = calculate_hist_of_img(img_array, return_normalized=True)  
    sorted_values = sorted(hist.keys())  
    ax.plot(sorted_values, [hist[val] for val in sorted_values], color='cyan')  
    ax.set_title(title)
    ax.set_xlabel("Value")
    ax.set_ylabel("Frequency")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))  
axes[0, 0].imshow(img_array, cmap="gray")
axes[0, 0].set_title("Original Image")
axes[0, 1].imshow(greedy_img, cmap="gray")
axes[0, 1].set_title("Greedy Approach")
axes[0, 2].imshow(non_greedy_img, cmap="gray")
axes[0, 2].set_title("Non-Greedy Approach")
axes[0, 3].imshow(post_disturbance_img, cmap="gray")
axes[0, 3].set_title("Post-Disturbance Approach")

plot_histogram(img_array, axes[1, 0], "Histogram of Original Image")
plot_histogram(greedy_img, axes[1, 1], "Histogram of Greedy Approached Image")
plot_histogram(non_greedy_img, axes[1, 2], "Histogram of Non-Greedy Approached Image")
plot_histogram(post_disturbance_img, axes[1, 3], "Histogram of Post-Disturbance Image")

plt.tight_layout()
plt.show()


def perform_hist_matching(
    img_array: np.ndarray,
    img_array_ref: np.ndarray,
    mode: str
) -> np.ndarray:
    source_hist = calculate_hist_of_img(img_array, return_normalized=True)
    target_hist = calculate_hist_of_img(img_array_ref, return_normalized=True)

    if mode == "greedy":
        mapping = greedy(source_hist, target_hist)
    elif mode == "non-greedy":
        mapping = non_greedy(source_hist, target_hist)
    elif mode == "post-disturbance": 
        d = calc_d(source_hist)  
        noisy_img = apply_random_noise(img_array, d)  
        noisy_hist = calculate_hist_of_img(noisy_img, return_normalized=True)  
        mapping = greedy(noisy_hist, target_hist)  
        return apply_hist_modification_transform(noisy_img, mapping)

    return apply_hist_modification_transform(img_array, mapping)



def plot_histogram(img_array, ax, title):
    hist = calculate_hist_of_img(img_array, return_normalized=True)  
    sorted_values = sorted(hist.keys())  
    ax.plot(sorted_values, [hist[val] for val in sorted_values], color="magenta")  
    ax.set_title(title)
    ax.set_xlabel("Value")
    ax.set_ylabel("Frequency")

processed_greedy = perform_hist_matching(img_array, img_reference, mode="greedy")
processed_non_greedy = perform_hist_matching(img_array, img_reference, mode="non-greedy")
processed_post_noise = perform_hist_matching(img_array, img_reference, mode="post-disturbance")

fig, axes = plt.subplots(2, 5, figsize=(20, 8))

axes[0, 0].imshow(img_array, cmap="gray")
axes[0, 0].set_title("Original Image")
axes[0, 1].imshow(img_reference, cmap="gray")
axes[0, 1].set_title("Reference Image")
axes[0, 2].imshow(processed_greedy, cmap="gray")
axes[0, 2].set_title("Greedy Approach Image")
axes[0, 3].imshow(processed_non_greedy, cmap="gray")
axes[0, 3].set_title("Non-Greedy Approach Image")
axes[0, 4].imshow(processed_post_noise, cmap="gray")
axes[0, 4].set_title("Post-Disturbance Image")

plot_histogram(img_array, axes[1, 0], "Original Image Hist")
plot_histogram(img_reference, axes[1, 1], "Reference Image Hist")
plot_histogram(processed_greedy, axes[1, 2], "Greedy Approach Hist")
plot_histogram(processed_non_greedy, axes[1, 3], "Non-Greedy Matching Approach Hist")
plot_histogram(processed_post_noise, axes[1, 4], "Post-Disturbance Approach Hist")

plt.tight_layout() 
plt.show()

