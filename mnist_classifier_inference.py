import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import onnxruntime as ort
import os
import time

if __name__ == "__main__":

    cwd = os.getcwd()
    images_path = cwd + '/data/inference_samples/'

    # importing the onnx model
    sess = ort.InferenceSession("model/mnist_classifier.onnx")
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    # the digits images should have black background and white digits
    images_names = os.listdir(images_path)
    images_count = len(images_names)
    print(f'\n--------- The Nr of test images: {images_count} -----------\n')

    accuracy = 0
    index = 1
    for image_name in images_names:
            
        image_path = os.path.join(images_path, image_name) 
        label = image_name.split('.')[0]  
        image = Image.open(image_path).convert('L').resize((28, 28))
        reshaped_image = np.array(image).reshape(1, 1, 28, 28)

        print(f'---------- Image Nr: {index} ----------')
        print(f'The Actual digit is: {label}')

        output_pred = sess.run([output_name], {input_name: reshaped_image.astype('float32')})[0]
        print(f'The Pred digit is: {output_pred.argmax()}\n')

        equals = (output_pred.argmax() == int(label))
        accuracy += np.mean(equals)

        index+=1
        time.sleep(2)

    print(f'\n---------- Overall Accuracy: {accuracy / images_count * 100}% ----------\n')
