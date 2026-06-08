import json
from django.shortcuts import render
from django.http import JsonResponse
from .pipeline import run_pipeline


def index(request):
    """Page d'accueil avec le formulaire."""
    return render(request, 'predictor/index.html')


def predict(request):
    """Lance le pipeline et retourne les résultats en JSON."""
    if request.method != 'POST':
        return JsonResponse({'error': 'Méthode non autorisée'}, status=405)

    data   = json.loads(request.body)
    ticker = data.get('ticker', '').strip().upper()
    period = data.get('period', '2y')

    if not ticker:
        return JsonResponse({'error': 'Veuillez entrer un symbole boursier.'}, status=400)

    try:
        results = run_pipeline(ticker, period)
        return JsonResponse(results)
    except ValueError as e:
        return JsonResponse({'error': str(e)}, status=400)
    except Exception as e:
        return JsonResponse({'error': f'Erreur inattendue : {str(e)}'}, status=500)
