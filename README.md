# l1indep : test d'indépendance basé sur la norme L1

Implémentation Python, testée et reproductible, du test d'indépendance de
**Berrahou, Bouzebda et Douge (2025)**, *A nonparametric distribution-free
test of independence among continuous random vectors based on L1-norm*,
Bernoulli 31(2), 1325-1350
([doi:10.3150/24-BEJ1772](https://doi.org/10.3150/24-BEJ1772),
[arXiv:2105.02164](https://arxiv.org/abs/2105.02164)).
À ma connaissance, aucune implémentation publique n'existait ; les auteurs
indiquent que leur code est en R, sans le diffuser.

Le test compare l'estimateur à noyau de la densité jointe au produit des
estimateurs marginaux, en distance L1 :

    V_n = ∫ | f_n(x) - Π_l f_{n,l}(x_l) | dx,
    T_n = (sqrt(n) V_n - a_n) / σ,

et rejette l'indépendance quand `T_n > z_{1-α}` (Théorème 3.2).

## Fidélité à l'article

Les numéros de théorèmes et de sections sont ceux de la version finale
(arXiv v3, version soumise à Bernoulli).

| Élément de l'article | Ici |
|---|---|
| Statistique `V_n`, centrage `a_n`, variance `σ²`, `T_n`, règle de rejet (Sections 2-3) | Implémentés, formule par formule |
| Noyau uniforme, une fenêtre par coordonnée, ensemble `C` (Section 6, Remarque 2.1) | Identiques |
| Intégration | Exacte ici ; numérique (`suave`) dans l'article |
| Choix de fenêtre par la méthode combinatoire de Devroye et Lugosi (Section 5) | **Non implémenté** : règle `c · s_k · n^{-1/(3d+1)}` à la place |
| Critère leave-one-out | Celui du preprint de 2021 (arXiv v1-v2), abandonné dans la version publiée ; fourni pour comparaison |
| Tableau 1 | 15 lignes sur 19 (sans les modèles GEV) ; 3 des 8 concurrents |
| Calibration par permutation, cas à trois coordonnées | Ajouts, hors article |

## Ce que contient le dépôt

```
src/l1indep/
  core.py          statistique V_n, centrage a_n, T_n, test (asymptotique, permutation)
  variance.py      constante σ² du Théorème 3.1 (noyau uniforme)
  bandwidth.py     critère leave-one-out du preprint de 2021 (hors version publiée)
  models.py        modèles de simulation : Section 6, exemples de Heller et al., cas vectoriels
  competitors.py   tests de référence : distance covariance, HSIC, HHG, L1 sur histogramme (2010)
tests/             70 tests (formules, intégration exacte, invariances, niveau)
scripts/           étude de Monte-Carlo et preuve de concept sur données réelles
results/           résultats CSV
data/              jeu de données Tecator (avec sa note de permission)
notebooks/demo.ipynb          démonstration et lecture de l'étude de Monte-Carlo
notebooks/poc_tecator.ipynb   preuve de concept : valider un modèle avec le test L1
docs/IMPLEMENTATION_NOTES.md   formules → code, et choix sur les points non précisés
```

## Utilisation

```python
import numpy as np
from l1indep import l1_independence_test

rng = np.random.default_rng(0)
x = rng.standard_normal(200)
y = x * rng.standard_normal(200)  # non corrélées mais dépendantes
data = np.column_stack([x, y])

result = l1_independence_test(data, dims=(1, 1))  # règle du Théorème 3.2
print(result.statistic, result.p_value, result.reject)

perm = l1_independence_test(
    data, dims=(1, 1), method="permutation", n_permutations=199, random_state=0
)
```

`dims` donne la dimension de chaque bloc : `(2, 1)` teste l'indépendance
entre un vecteur de dimension 2 et une variable, `(1, 1, 1)` l'indépendance
mutuelle de trois variables.

## Points clés de l'implémentation

* **Intégrales exactes.** Avec le noyau uniforme de l'article, tous les
  estimateurs sont constants par morceaux : `V_n` et `a_n` sont calculés
  exactement comme des sommes finies, sans quadrature, en un temps
  proportionnel au nombre de cellules. Des tests recalculent les deux
  quantités à partir des définitions de l'article, y compris pour trois
  blocs et pour des blocs de dimension 2.
* **σ² exact.** La constante du Théorème 3.1 est ramenée à une intégrale en
  dimension 1 ; elle est vérifiée contre la forme fermée en dimension 1
  (`3/2 - 4/π`) et contre une quadrature directe en dimensions 2 et 3.
* **Écarts avec l'article** (choix de la fenêtre, modèles et concurrents
  manquants) : chacun est expliqué dans `docs/IMPLEMENTATION_NOTES.md`.
* **Ajout :** une calibration par permutation de la même statistique, de
  niveau exact, pour juger la calibration asymptotique. Seul l'estimateur
  joint est recalculé à chaque permutation.
* **Limite :** la grille a `(2n)^d` cellules. Le calcul est immédiat en
  dimension 2 ; en dimension 3 il faut `n ≤ 130` environ.

## Résultats principaux

α = 5 %, n = 50, 1000 répétitions, 199 permutations : le protocole du
Tableau 1 de l'article. « L1 article » : valeurs de la version finale.
« LOO » : fenêtre leave-one-out du preprint de 2021.

Puissance (lignes « Indep = No ») :

| Modèle | L1 article | L1 `c = 1` | L1 LOO | L1 permutation | HSIC | HHG | dCov |
|---|---|---|---|---|---|---|---|
| W | 1 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 0,749 |
| Parabola | 0,972 | 0,899 | 0,989 | 0,923 | 0,992 | 0,995 | 0,957 |
| 2 Parabolas | 0,996 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 0,285 |
| Circle | 1 | 0,999 | 0,984 | 0,999 | 0,821 | 0,978 | 0,000 |
| Y = Xε | 0,892 | 0,811 | 0,938 | 0,950 | 0,957 | 0,991 | 0,664 |
| Diamond | 0,473 | 0,259 | 0,390 | 0,360 | 0,548 | 0,665 | 0,041 |

Niveau (indépendance) :

| Modèle | L1 article | L1 `c = 1` | L1 LOO | L1 permutation |
|---|---|---|---|---|
| IndNorm | 0,023 | 0,010 | 0,021 | 0,046 |
| Y = Xε (marges) | 0,025 | 0,006 | 0,010 | 0,057 |
| W | 0,058 | 0,045 | 0,044 | 0,047 |
| Parabola | 0,041 | 0,029 | 0,024 | 0,044 |
| 2 Parabolas | 0,032 | 0,031 | 0,036 | 0,046 |
| Circle | 0,055 | 0,035 | 0,035 | 0,049 |
| Diamond | 0,033 | 0,029 | 0,022 | 0,044 |
| 4 Clouds | 0,055 | 0,047 | 0,088 | 0,051 |

![Courbes de puissance](figures/power.png)

* **Les puissances de l'article sont retrouvées** sur W, Parabola,
  2 Parabolas, Circle et Y = Xε. Sur Diamond, le test est moins puissant
  ici (0,26 à 0,41 contre 0,473) ; la fenêtre, qui n'est pas celle de
  l'article, est l'explication la plus plausible.
* **Les tests concurrents retrouvent les valeurs de l'article** à quelques
  points près (Diamond : HHG 0,665 contre 0,643 ; HSIC 0,548 contre 0,510
  pour dHSIC). Seul écart notable : la distance covariance sur W (0,75
  contre 0,915).
* Le test L1 est nettement plus puissant que la distance covariance et HSIC
  pour les dépendances locales ou oscillantes (modèles sinusoïdal et du
  disque), comme dans la Figure 1 de l'article.
* **La règle asymptotique est conservatrice sur les données à queues, dans
  l'article comme ici** (article : 0,023 sur IndNorm ; ici 0,010 à 0,021),
  et proche de 5 % sur les densités à support borné. L'étude de convergence
  (notebook, section 3) en donne la raison : `T_n` est bien centré, mais
  son écart-type n'atteint 1 que lentement (0,75 à n = 50 et 0,90 à n = 800
  sur données normales ; 0,82 à 0,94 sur données uniformes, où le niveau
  est de 4 à 5 % dès n = 50).
* **« 4 Clouds »** est un exemple *indépendant* dans le paquet R `HHG` ;
  tous les tests y rejettent à environ 5 %. L'article rapporte une puissance
  de 1 sur cette ligne : il utilise une autre définition, à chercher dans
  Fan et al. (2017), qu'il cite pour ces exemples.
* **La fenêtre leave-one-out du preprint est libérale sur certains modèles**
  (9 % sur 4 Clouds, 9 % sur le disque à θ = 0, n = 200), car elle dépend
  de la loi jointe.
* **Face au test L1 sur histogramme de Gretton et Györfi (2010)** (ajout,
  hors article), le test à noyau est nettement plus puissant avec les
  règles asymptotiques publiées : 0,81 contre 0,27 sur Y = Xε, 1,00 contre
  0,63 sur W, 0,84 contre 0,01 sur le sinusoïdal de fréquence 3. La règle
  de 2010 a un niveau de 0,1 à 0,7 %.
* **En dimension 3** (au-delà de l'article), la règle asymptotique avec
  `c = 1` ne rejette jamais à n = 100 ; avec `c = 2` ou par permutation, le
  test détecte une dépendance mutuelle entre trois variables indépendantes
  deux à deux (puissance 0,96 à 0,99).

![Convergence de T_n](figures/convergence.png)

Le détail est dans `notebooks/demo.ipynb`.

## Preuve de concept sur données réelles

Jeu de données Tecator (215 échantillons de viande : teneurs en eau, gras,
protéines et spectre d'absorbance). Un modèle de régression est adéquat si
ses résidus sont indépendants des covariables ; pour un modèle linéaire, la
corrélation de Pearson vaut zéro par construction et ne peut rien dire.

p-valeurs sur l'échantillon complet (n = 215, 999 permutations). « L1
histogramme » est le test L1 antérieur de Gretton et Györfi (2010), « L1
noyau » celui de l'article, tous deux avec leur règle asymptotique :

| Modèle testé | Pearson | Spearman | dCov | HSIC | HHG | L1 histogramme (2010) | L1 noyau (article) | L1 noyau, permutation |
|---|---|---|---|---|---|---|---|---|
| M1 : protéines ~ gras (résidus contre gras) | 1,000 | 0,302 | 0,049 | 0,004 | 0,001 | 0,317 | < 0,001 | 0,001 |
| M3 : eau / (100 − gras) constant | 0,559 | 0,715 | 0,218 | 0,198 | 0,003 | 0,974 | < 0,001 | 0,001 |
| M4 : gras ~ 5 composantes du spectre | 1,000 | < 0,001 | 0,001 | 0,001 | 0,001 | < 0,001 | < 0,001 | 0,001 |

![Fréquence de rejet par sous-échantillonnage](figures/poc_subsampling.png)

* Le test L1 de l'article détecte des défauts de modèle invisibles pour la
  corrélation, et, sur M3, manqués aussi par la distance covariance et
  HSIC ; seul HHG fait jeu égal.
* **Il fait beaucoup mieux que le test L1 sur histogramme de 2010**, qui ne
  rejette ni M1 ni M3 et ne détecte le défaut que dans 0 à 2,5 % des
  sous-échantillons (jusqu'à 28 % une fois calibré par permutation), contre
  98 à 100 % pour le test à noyau à n = 150.
* La règle asymptotique donne une p-valeur en quelques millisecondes, sans
  rééchantillonnage (HHG : 8 secondes avec 999 permutations) ; elle est en
  contrepartie moins sensible que la version par permutation.
* Contrôles négatifs (résidus mélangés, modèle bien spécifié) : 2,5 à 4,5 %
  de rejets pour le test L1, au niveau nominal de 5 %.
* Bloc vectoriel (résidus contre deux composantes du spectre) : rejet dans
  100 % des sous-échantillons de taille 100.

Limites : un seul jeu de données, des teneurs arrondies (ex æquo), et aucun
des modèles essayés n'est accepté. Le détail et les réserves sont dans
`notebooks/poc_tecator.ipynb`.

## Reproduire

```bash
pip install -e ".[experiments,dev]"
pytest                                  # tests unitaires
ruff check . && ruff format --check . && pycodestyle --max-line-length=79 src tests scripts
python scripts/run_simulations.py --workers 4      # étude complète
python scripts/run_simulations.py --only table1    # une seule expérience
python scripts/run_simulations.py --quick --out /tmp/essai   # essai rapide
python scripts/run_poc_tecator.py --workers 4      # preuve de concept (Tecator)
```

L'étude complète demande environ 2 heures de calcul cumulé (53 minutes sur
2 cœurs) ; le test HHG et les permutations en représentent la moitié.
Toutes les simulations utilisent des graines fixées : les résultats sont
reproductibles à l'identique.

Pour exécuter le notebook avec l'environnement où `l1indep` est installé :

```bash
python -m pip install nbconvert ipykernel
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/demo.ipynb
```

## Licence

MIT.
