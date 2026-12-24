"""Package d'évaluation réutilisable : compare un modèle candidate au baseline de production.

Il ne dépend ni de l'API ni de l'interface. Les modules s'enchaînent dans cet ordre :

    1. L{evaluations.data_collect} : lit et valide les fichiers (CSV + GeoJSON) ;
    2. L{evaluations.matching} : apparie chaque prédiction avec un objet de vérité terrain ;
    3. L{evaluations.metrics} : compte TP / FP / FN et calcule rappel et précision ;
    4. L{evaluations.operating_points} : cherche à quel seuil comparer les deux modèles ;
    5. L{evaluations.uncertainty} : donne l'intervalle de confiance des différences ;
    6. L{evaluations.matrice_confusion} : compte les véhicules bien localisés mais mal classés ;
    7. L{evaluations.average_precision} : résume la qualité d'un modèle sans choisir de seuil ;
    8. L{evaluations.calibration} : vérifie si le score annoncé correspond à la réalité.

L'enchaînement complet est fait par L{run_evaluation.run_evaluation}.
"""
