FROM intel/intel-extension-for-pytorch:latest

WORKDIR /app

LABEL developer="Abdulaziz Al-Tayar"
LABEL description="MNIST Classifier"
LABEL framework="Pytorch"

COPY requirements.txt /app/
COPY model/ /app/model/
COPY data/inference_samples/ /app/data/inference_samples/
COPY mnist_classifier_inference.py /app/

RUN pip install -r requirements.txt

CMD ["python", "mnist_classifier_inference.py"]
