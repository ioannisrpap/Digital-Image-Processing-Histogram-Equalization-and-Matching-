from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import deque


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