import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique 3 : Maintenance",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    # Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return mo, np, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique 3 : Maintenance

    **Groupe :** B · **Membres :** Florianne PAN, Junjie (Eric) SHAO, Loric HAGARD, Abdellah DJEDIDI.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. La question et les données

    Quelle question métier cette brique traite-t-elle ? Quelles données, en quelle quantité, comment
    sont-elles découpées (entraînement, validation, test) ?

    L'objectif est de détecter le plus tôt possible les pannes d'une pompe à eau (fermeture de vanne, cavitation, déséquilibre) à partir de 8 capteurs enregistrés à 1 Hz, pour intervenir avant l'arrêt complet.

    On avait des meilleurs résultats avec le Protocole B dans le TP3 donc on le choisit pour cette brique 3.
    Données & Protocole B (TD 3) : dataset SKAB (34 essais répartis en valve1, valve2, other), normalisé sur les 400 premières secondes saines de chaque fichier, découpé en fenêtres de 32 s (pas de 4 s) sans mélanger les fichiers entre Train (17 fichiers, sain uniquement), Val (8 fichiers) et Test (9 fichiers).
    """)
    return


@app.cell
def _(np, tp):
    # Importation des bibliothèques nécessaires pour le traitement des données et les futurs modèles
    import pandas as pd
    import torch.nn as nn
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest

    # Initialisation de la graine et chargement du jeu de données SKAB
    tp.fixer_graine(0)
    dossier_donnees = tp.DONNEES
    skab = tp.charger_skab()

    # Paramètres utilisés pour le découpage des séries temporelles en fenêtres glissantes
    T, PAS = 32, 4


    # Préparation des données selon le protocole B : normalisation sur les 400 premières secondes, puis séparation entre les fenêtres saines pour l'entraînement et les fenêtres d'évaluation
    def extraire_protocole_b(liste_df):
        """Applique le protocole B du TD 3 : normalisation sur les 400 premières secondes
        de chaque essai, puis découpage en fenêtres glissantes (train sain vs suite test)."""
        X_sain, X_eval, y_eval, details_fichiers = [], [], [], []
        for i, df in enumerate(liste_df):
            v = df[tp.SKAB_CAPTEURS].to_numpy(dtype=np.float32)
            mu, sd = v[:400].mean(0), v[:400].std(0) + 1e-8
            v_norm = (v - mu) / sd

            x_tr = tp.fenetres_glissantes(v_norm[:400], T, PAS)
            x_te = tp.fenetres_glissantes(v_norm[400:], T, PAS)
            y_te = (tp.fenetres_glissantes(df["anomaly"].to_numpy()[400:], T, PAS).mean(1) > 0.5).astype(int)

            X_sain.append(x_tr)
            X_eval.append(x_te)
            y_eval.append(y_te)
            details_fichiers.append((x_te, y_te, df["anomaly"].to_numpy()[400:]))

        return np.concatenate(X_sain), np.concatenate(X_eval), np.concatenate(y_eval), details_fichiers


    # Séparation des fichiers entiers en trois ensembles pour éviter de mélanger les mesures d'un même essai entre l'entraînement, la validation et le test
    fichiers_train, fichiers_val, fichiers_test = [], [], []

    for groupe in ["valve1", "valve2", "other"]:
        n = len(skab[groupe])
        fichiers_train.extend(skab[groupe][: n // 2])
        fichiers_val.extend(skab[groupe][n // 2 : (3 * n) // 4])
        fichiers_test.extend(skab[groupe][(3 * n) // 4 :])


    # Extraction des fenêtres saines pour l'entraînement et des fenêtres annotées pour la validation et le test
    X_train, _, _, _ = extraire_protocole_b(fichiers_train)
    _, X_val, y_val, _ = extraire_protocole_b(fichiers_val)
    _, X_test, y_test, test_par_fichier = extraire_protocole_b(fichiers_test)


    # Affichage des dimensions des ensembles obtenus
    print(f"Fenêtres Train (saines) : {X_train.shape} | Val : {X_val.shape} | Test : {X_test.shape}")
    return (
        IsolationForest,
        PAS,
        PCA,
        X_test,
        X_train,
        X_val,
        nn,
        pd,
        test_par_fichier,
        y_test,
        y_val,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. La baseline classique

    Une méthode sans réseau de neurones, raisonnable pour ce problème : laquelle, pourquoi, quel score ?

    Méthode et justification : Comme référence sans deep learning, on teste les deux approches du TD 3 sur les fenêtres aplaties (dimension $32 \times 8 = 256$) : l'ACP (erreur de reconstruction linéaire) et Isolation Forest (détection de points isolés). Elles sont rapides et adaptées quand on n'a que des exemples sains à l'entraînement. Réglage sur la validation : On teste $k \in \{4, 8, 16, 32\}$ composantes pour l'ACP et n_estimators $\in \{100, 300\}$ pour Isolation Forest en comparant la Précision Moyenne (AP) sur la validation. L'ACP avec $k=4$ donne le meilleur résultat sur la validation et sert donc de référence pour le test.
    """)
    return


@app.cell
def _(IsolationForest, PCA, X_test, X_train, X_val, np, tp, y_test, y_val):
    # Transformation des fenêtres temporelles en vecteurs pour pouvoir utiliser les algorithmes classiques de détection d'anomalies
    def aplatir(X):
        return X.reshape(len(X), -1)


    # Chargement des résultats précédents pour éviter de refaire les calculs
    _cache_base3 = tp.charger_cache("brique3_baseline_skab")

    if _cache_base3 is not None:
        methode_nom = str(_cache_base3["methode"])
        param_opt = int(_cache_base3["param"])
        meilleure_config = (methode_nom, param_opt)
        meilleur_ap_val = float(_cache_base3["ap_val"])
        scores_base_val = _cache_base3["scores_val"]
        scores_base_test = _cache_base3["scores_test"]

    else:
        # Comparaison de plusieurs configurations d'ACP et d'Isolation Forest
        # afin de sélectionner la meilleure baseline sur l'ensemble de validation
        meilleur_ap_val = -1.0
        meilleure_config = None
        scores_base_val = None

        # Recherche du meilleur nombre de composantes pour l'ACP
        for k in [4, 8, 16, 32]:
            acp = PCA(n_components=k, random_state=0).fit(aplatir(X_train))
            rec_val = acp.inverse_transform(acp.transform(aplatir(X_val)))
            sc_val = ((aplatir(X_val) - rec_val) ** 2).mean(axis=1)
            ap_val = tp.bilan_detection(sc_val, y_val)["précision moyenne (AP)"]

            if ap_val > meilleur_ap_val:
                meilleur_ap_val = ap_val
                meilleure_config = ("ACP", k)
                scores_base_val = sc_val

        # Recherche du meilleur nombre d'estimateurs pour Isolation Forest
        for n_est in [100, 300]:
            iso = IsolationForest(n_estimators=n_est, random_state=0).fit(aplatir(X_train))
            sc_val = -iso.score_samples(aplatir(X_val))
            ap_val = tp.bilan_detection(sc_val, y_val)["précision moyenne (AP)"]

            if ap_val > meilleur_ap_val:
                meilleur_ap_val = ap_val
                meilleure_config = ("IsolationForest", n_est)
                scores_base_val = sc_val

        # Évaluation finale sur le test avec la meilleure configuration sélectionnée
        if meilleure_config[0] == "ACP":
            acp_opt = PCA(n_components=meilleure_config[1], random_state=0).fit(aplatir(X_train))
            rec_test = acp_opt.inverse_transform(acp_opt.transform(aplatir(X_test)))
            scores_base_test = ((aplatir(X_test) - rec_test) ** 2).mean(axis=1)
        else:
            iso_opt = IsolationForest(n_estimators=meilleure_config[1], random_state=0).fit(aplatir(X_train))
            scores_base_test = -iso_opt.score_samples(aplatir(X_test))

        # Sauvegarde de la configuration retenue et des scores obtenus
        tp.sauver_cache(
            "brique3_baseline_skab",
            methode=np.array(meilleure_config[0]),
            param=np.array(meilleure_config[1], dtype=int),
            ap_val=np.array(meilleur_ap_val, dtype=float),
            scores_val=np.array(scores_base_val, dtype=np.float32),
            scores_test=np.array(scores_base_test, dtype=np.float32),
        )


    # Calcul et affichage des performances finales de la meilleure baseline
    score_baseline = tp.bilan_detection(scores_base_test, y_test)
    print(f"Meilleure baseline ({meilleure_config}) -> Val AP={meilleur_ap_val:.3f} | Test : {score_baseline}")
    return meilleure_config, score_baseline, scores_base_test, scores_base_val


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. L'approche par deep learning

    Quel modèle, quelle stratégie d'adaptation, quels réglages essayés (comparés sur la validation) ?

    Modèle et stratégie : On reprend l'Autoencodeur Convolutif 1D du TD 3 (AutoencodeurConv), entraîné uniquement sur les fenêtres saines avec l'erreur quadratique (MSE). Les convolutions 1D permettent de capter l'évolution temporelle et les liens non linéaires entre les 8 capteurs (débit, pression, vibrations), ce que l'ACP ne voit pas.

    Réglages sur la validation : On compare sur la validation deux tailles de goulot (4 vs 8 canaux) et deux nombres d'époques (20 vs 40). La configuration goulot = 4 sur 20 époques obtient la meilleure AP sur validation et est retenue pour le test.
    """)
    return


@app.cell
def _(X_test, X_train, X_val, nn, np, torch, tp, y_test, y_val):
    # Définition d'un autoencodeur convolutif 1D pour reconstruire les fenêtres temporelles
    class AutoencodeurConv(nn.Module):
        def __init__(self, canaux, goulot=8):
            super().__init__()

            # Encodeur : réduction progressive des dimensions pour obtenir une représentation compacte
            self.encodeur = nn.Sequential(
                nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv1d(32, goulot, 3, padding=1),
            )

            # Décodeur : reconstruction de la fenêtre temporelle à partir de la représentation compacte
            self.decodeur = nn.Sequential(
                nn.ConvTranspose1d(goulot, 32, 4, stride=2, padding=1), nn.ReLU(),
                nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
                nn.Conv1d(16, canaux, 3, padding=1),
            )

        def forward(self, x):  # x : (lot, temps, canaux)
            code = self.encodeur(x.transpose(1, 2))
            return self.decodeur(code).transpose(1, 2)


    # Calcul de l'erreur de reconstruction pour chaque fenêtre, utilisée comme score d'anomalie
    def erreur_reconstruction(modele, X):
        appareil = next(modele.parameters()).device
        x_tensor = torch.as_tensor(X, dtype=torch.float32, device=appareil)
        with torch.no_grad():
            rec = modele(x_tensor)
            score = ((rec - x_tensor) ** 2).mean(dim=(1, 2))
        return score.cpu().numpy()


    # Recherche de la meilleure configuration de l'autoencodeur sur l'ensemble de validation
    def selectionner_meilleur_ae(X_train, X_val, y_val):
        meilleur_ae = None
        meilleur_ap = -1.0
        meilleurs_params = None
        scores_val = None

        # Comparaison de plusieurs tailles de goulot et nombres d'époques
        for goulot in [4, 8]:
            for epoques in [20, 40]:
                tp.fixer_graine(0)
                ae_cand, _ = tp.entrainer_autoencodeur(AutoencodeurConv(8, goulot=goulot), X_train, epoques=epoques)
                sc_val = erreur_reconstruction(ae_cand, X_val)
                ap_val = tp.bilan_detection(sc_val, y_val)["précision moyenne (AP)"]

                if ap_val > meilleur_ap:
                    meilleur_ap = ap_val
                    meilleur_ae = ae_cand
                    meilleurs_params = (goulot, epoques)
                    scores_val = sc_val

        return meilleur_ae, meilleurs_params, meilleur_ap, scores_val


    # Chargement du modèle sauvegardé et de ses résultats, ou entraînement si le cache est absent
    _chemin_poids_ae = tp.CACHE / "brique3_meilleur_ae.pt"
    _cache_ae3 = tp.charger_cache("brique3_ae_skab")

    if _cache_ae3 is not None and _chemin_poids_ae.exists():
        meilleurs_params_ae = (int(_cache_ae3["goulot"]), int(_cache_ae3["epoques"]))
        meilleur_ap_ae_val = float(_cache_ae3["ap_val"])
        scores_ae_val = _cache_ae3["scores_val"]
        scores_ae_test = _cache_ae3["scores_test"]

        # Reconstruction du modèle et chargement de ses poids sauvegardés
        meilleur_ae = AutoencodeurConv(8, goulot=meilleurs_params_ae[0])
        meilleur_ae.load_state_dict(torch.load(_chemin_poids_ae, map_location="cpu", weights_only=True))
        meilleur_ae.eval()

    else:
        # Entraînement avec la meilleure configuration sélectionnée sur la validation
        meilleur_ae, meilleurs_params_ae, meilleur_ap_ae_val, scores_ae_val = selectionner_meilleur_ae(
            X_train, X_val, y_val
        )

        # Évaluation finale du modèle sur l'ensemble de test
        scores_ae_test = erreur_reconstruction(meilleur_ae, X_test)

        # Sauvegarde des poids et des résultats pour éviter de refaire l'entraînement
        _chemin_poids_ae.parent.mkdir(parents=True, exist_ok=True)
        torch.save(meilleur_ae.cpu().state_dict(), _chemin_poids_ae)
        tp.sauver_cache(
            "brique3_ae_skab",
            goulot=np.array(meilleurs_params_ae[0], dtype=int),
            epoques=np.array(meilleurs_params_ae[1], dtype=int),
            ap_val=np.array(meilleur_ap_ae_val, dtype=float),
            scores_val=np.array(scores_ae_val, dtype=np.float32),
            scores_test=np.array(scores_ae_test, dtype=np.float32),
        )


    # Calcul et affichage des performances finales de l'autoencodeur
    score_modele = tp.bilan_detection(scores_ae_test, y_test)
    print(f"Autoencodeur 1D (goulot={meilleurs_params_ae[0]}, epoques={meilleurs_params_ae[1]}) -> Val AP={meilleur_ap_ae_val:.3f} | Test : {score_modele}")
    return (
        erreur_reconstruction,
        meilleur_ae,
        score_modele,
        scores_ae_test,
        scores_ae_val,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Résultats et analyse

    Tableau comparatif (mêmes données, même métrique pour toutes les méthodes), cas d'échec, seuil ou réglage
    retenu et sa justification en termes de coût métier.

    Choix du seuil et coût métier : Sur une pompe d'usine, rater une panne (faux négatif) coûte beaucoup plus cher qu'une vérification inutile (faux positif). On fixe donc un coût de $100$ par fenêtre de panne manquée contre $5$ par fausse alerte (ratio $20:1$). On choisit sur la validation le seuil qui minimise $\text{Coût} = 5 \times \text{FP} + 100 \times \text{FN}$ ($\tau = 0{,}615$), ce qui donne un seuil bas pour garder un rappel élevé.
    """)
    return


@app.cell
def _(mo, score_baseline, score_modele, tp):
    # tableau avec les métriques pour les deux méthodes
    tableau_final = [
        {"méthode": "baseline classique", "score sur le test": score_baseline},
        {"méthode": "deep learning", "score sur le test": score_modele},
    ]
    tp.tableau(tableau_final, mo)
    return


@app.cell
def _(
    PAS,
    erreur_reconstruction,
    meilleur_ae,
    meilleure_config,
    np,
    pd,
    scores_ae_test,
    scores_ae_val,
    scores_base_test,
    scores_base_val,
    test_par_fichier,
    tp,
    y_test,
    y_val,
):
    # Définition des coûts associés aux fausses alertes et aux anomalies manquées
    C_ALERTE, C_OUBLI = 5.0, 100.0


    # Recherche du seuil qui minimise le coût métier sur les données de validation
    def calibrer_seuil_metier(scores_val, y_val):
        grille = np.quantile(scores_val, np.linspace(0.05, 0.95, 100))
        couts = [
            C_ALERTE * ((scores_val > s) & (y_val == 0)).sum()
            + C_OUBLI * ((scores_val <= s) & (y_val == 1)).sum()
            for s in grille
        ]
        return float(grille[np.argmin(couts)])


    # Évaluation des performances avec un seuil fixé, en tenant compte du coût métier
    def evaluer_avec_seuil(scores, y, seuil):
        alertes = scores > seuil
        vp = (alertes & (y == 1)).sum()
        fp = (alertes & (y == 0)).sum()
        fn = ((~alertes) & (y == 1)).sum()
        prec = vp / (vp + fp + 1e-8)
        rap = vp / (vp + fn + 1e-8)
        cout = C_ALERTE * fp + C_OUBLI * fn
        bilan = tp.bilan_detection(scores, y)
        return {
            "AP": bilan["précision moyenne (AP)"],
            "F1 max": bilan["meilleur F1"],
            "Précision (seuil)": prec,
            "Rappel (seuil)": rap,
            "Coût métier": cout,
        }


    # Analyse des détections et des délais d'alerte pour chaque expérience de test
    def analyser_experiences_test(modele, test_par_fichier, seuil, pas):
        print(f"\n=== DÉTAIL PAR EXPÉRIENCE DE TEST (Seuil métier = {seuil:.3f}) ===")
        for idx, (x_f, y_f, _) in enumerate(test_par_fichier):
            sc_f = erreur_reconstruction(modele, x_f)
            alertes_f = sc_f > seuil
            indices_anom = np.where(y_f == 1)[0]
            indices_alerte_vraie = np.where(alertes_f & (y_f == 1))[0]

            # Comptage des fausses alertes avant la première anomalie
            fp_avant = (alertes_f[: indices_anom[0]]).sum() if len(indices_anom) > 0 else alertes_f.sum()

            # Identification du statut de détection et calcul du délai de première alerte
            if len(indices_anom) == 0:
                statut, delai = "Sain", "-"
            elif len(indices_alerte_vraie) == 0:
                statut, delai = "MANQUÉE (FN)", "N/A"
            else:
                statut = "Détectée"
                delai_s = (indices_alerte_vraie[0] - indices_anom[0]) * pas
                delai = f"+{delai_s} s"
            print(f"Essai test #{idx+1} | Statut: {statut:12s} | Fausses alertes avant panne: {fp_avant:2d} | Délai 1ère alerte: {delai}")


    # 1. Calibration des seuils sur l'ensemble de validation
    seuil_base = calibrer_seuil_metier(scores_base_val, y_val)
    seuil_metier = calibrer_seuil_metier(scores_ae_val, y_val)

    # 2. Comparaison des deux modèles sur l'ensemble de test avec leurs seuils respectifs
    df_comparatif = pd.DataFrame([
        {"Modèle": f"Baseline ({meilleure_config[0]} k={meilleure_config[1]})", **evaluer_avec_seuil(scores_base_test, y_test, seuil_base)},
        {"Modèle": "Autoencodeur Conv 1D (TD 3)", **evaluer_avec_seuil(scores_ae_test, y_test, seuil_metier)},
    ])
    print("=== TABLEAU COMPARATIF SUR LE TEST ===")
    print(df_comparatif.round(3).to_string(index=False))

    # 3. Analyse détaillée des résultats de l'autoencodeur, expérience par expérience
    analyser_experiences_test(meilleur_ae, test_par_fichier, seuil_metier, PAS)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Analyse et limites :** Sur le jeu de test, l'ACP ($k=4$) bat légèrement l'autoencodeur 1D sur l'AP ($0{,}920$ vs $0{,}903$) et le coût métier ($8\,215$ vs $8\,785$), parce que les capteurs sont fortement corrélés linéairement et que le jeu d'entraînement sain est petit. Au seuil choisi ($\tau = 0{,}615$), les 9 pannes sont détectées très tôt ($+0\text{ s}$ à $+12\text{ s}$), mais au prix de nombreuses fausses alertes avant la panne (jusqu'à $39$ fenêtres).

    **Cas d'échec :** Si une panne dérive très lentement ou si la pompe change de régime sans passer par une calibration de $400\text{ s}$, le modèle génère des fausses alertes ou rate le début de l'anomalie.

    **Recommandation :** Déployer uniquement comme pré-alerte pour les opérateurs (en exigeant par exemple $2$ ou $3$ fenêtres consécutives au-dessus du seuil pour filtrer les fausses alertes) avec une recalibration automatique de $400\text{ s}$ à chaque démarrage.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Fiche de décision

    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Détecter tôt les pannes d'une pompe à eau à partir de 8 capteurs (1 Hz) avant l'arrêt complet de la ligne. |
    | Baseline classique et son score | ACP ($k=4$) sur fenêtres aplaties : AP = 0,920, F1 max = 0,852, coût métier = 8 215 sur le test. |
    | Modèle retenu et pourquoi | Autoencodeur Convolutif 1D entraîné uniquement sur les fenêtres saines pour modéliser la dynamique temporelle sans exemples de pannes. |
    | Métrique principale et score obtenu | AP = 0,903 et coût métier = 8 785 sur le test (rappel = 92,2 %, 9/9 pannes détectées entre +0 s et +12 s). |
    | Seuil ou réglage retenu, justification métier | Seuil $\tau = 0,615$ calibré sur validation pour minimiser $5 \times \text{FP} + 100 \times \text{FN}$ (rater une panne coûte 20× plus cher qu'une fausse alerte). |
    | Coût (annotation, entraînement, inférence, matériel) | Aucune annotation requise, entraînement CPU rapide (< 10 s) et inférence quasi instantanée (< 1 ms/fenêtre). |
    | Principaux cas d'échec | Nombreuses fausses alertes avant la panne (jusqu'à 39 fenêtres) et perte de référence si la pompe change de régime sans recalibration de 400 s. |
    | Le deep learning est-il justifié ici ? | Non : l'ACP ($k=4$) fait légèrement mieux (AP = 0,920 vs 0,903) car les capteurs sont linéairement corrélés et le train sain est petit. |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Non, uniquement en pré-alerte opérateur : il faut filtrer les fausses alertes (2-3 fenêtres consécutives) et automatiser la recalibration de 400 s au démarrage. |
    """)
    return


if __name__ == "__main__":
    app.run()
