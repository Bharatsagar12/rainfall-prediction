from django.shortcuts import render
from .utils import train_models, predict_rainfall
import os


def index(request):
    return render(request, 'index.html')


def upload(request):

    message = ""

    if request.method == 'POST':

        file = request.FILES['file']

        os.makedirs("media", exist_ok=True)

        file_path = f"media/{file.name}"

        with open(file_path, 'wb+') as destination:
            for chunk in file.chunks():
                destination.write(chunk)

        message = train_models(file_path)

    return render(request, 'upload.html',
                  {'message': message})


def predict(request):

    result = None

    if request.method == 'POST':

        year = int(request.POST['year'])
        month = int(request.POST['month'])

        svr_result, mlp_result = predict_rainfall(
            year,
            month
        )

        result = {
            'svr': svr_result,
            'mlp': mlp_result
        }

    return render(request,
                  'predict.html',
                  {'result': result})