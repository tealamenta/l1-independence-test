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
| Intégration | Exacte ici jusqu'à 2 ou 3 coordonnées, par Monte-Carlo au-delà (avec erreur-type) ; numérique (`suave`) dans l'article |
| Choix de fenêtre par la méthode combinatoire de Devroye et Lugosi (Section 5) | Implémenté (`select_bandwidths_combinatorial`) ; l'article ne donne ni les fenêtres candidates ni la taille du sous-échantillon, qui sont des choix faits ici |
| Fenêtre par défaut | Règle `c · s_k · n^{-1/(3d+1)}`, `c = 1` (choix fait ici) |
| Critère leave-one-out | Annexe : celui du preprint de 2021 (arXiv v1-v2), abandonné dans la version publiée ; gardé pour montrer pourquoi |
| Tableau 1 | 15 lignes sur 19 (sans les modèles GEV, dont les paramètres ne sont pas publiés) ; 3 des 8 concurrents |
| Calibration par permutation, cas à trois, quatre et six coordonnées | Ajouts, hors article |

## Ce que contient le dépôt

```
src/l1indep/
  core.py          statistique V_n, centrage a_n, T_n, test (asymptotique, permutation)
  variance.py      constante σ² du Théorème 3.1 (noyau uniforme)
  combinatorial.py choix de fenêtre par la méthode combinatoire (Section 5)
  bandwidth.py     annexe : critère leave-one-out du preprint de 2021
  models.py        modèles de simulation : Section 6, exemples de Heller et al., cas vectoriels
  competitors.py   tests de référence : distance covariance, HSIC, HHG, L1 sur histogramme (2010)
tests/             90 tests (formules, intégration exacte, invariances, niveau)
scripts/           étude de Monte-Carlo et preuve de concept sur données réelles
results/           résultats CSV
data/              jeux de données Tecator (avec sa note de permission) et Engel
notebooks/demo.ipynb          démonstration et lecture de l'étude de Monte-Carlo
notebooks/poc_tecator.ipynb   preuve de concept : valider un modèle avec le test L1
notebooks/poc_engel.ipynb     seconde preuve de concept, sur les données d'Engel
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

Fenêtre choisie par la méthode combinatoire de la Section 5 de l'article :

```python
from l1indep import select_bandwidths_combinatorial

choice = select_bandwidths_combinatorial(data)
result = l1_independence_test(data, dims=(1, 1), bandwidths=choice.bandwidths)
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
* **Au-delà de trois coordonnées : intégration par Monte-Carlo.** La
  grille a `(2n)^d` cellules : le calcul exact est immédiat en dimension 2
  et demande `n ≤ 130` environ en dimension 3. Avec
  `integration="monte_carlo"`, `V_n` est estimé par tirages dans `f_n`
  (`V_n = 2 E[(1 − g/f_n)₊]`, terme borné), `a_n` reste exact, et
  l'erreur-type de `T_n` est renvoyée. Limite restante : chaque bloc doit
  avoir au plus 3 coordonnées.

## Résultats principaux

α = 5 %, n = 50, 1000 répétitions, 199 permutations : le protocole du
Tableau 1 de l'article. « L1 article » : valeurs de la version finale.
« LOO » : fenêtre leave-one-out du preprint de 2021.

Puissance (lignes « Indep = No ») :

| Modèle | L1 article | L1 `c = 1` | L1 LOO | L1 permutation | HSIC | HHG | dCov |
|---|---|---|---|---|---|---|---|
| W | 1 | 1,000 | 0,996 | 1,000 | 0,986 | 0,997 | 0,915 |
| Parabola | 0,972 | 0,835 | 0,966 | 0,886 | 0,956 | 0,974 | 0,914 |
| 2 Parabolas | 0,996 | 1,000 | 0,999 | 0,999 | 0,995 | 1,000 | 0,375 |
| Circle | 1 | 0,998 | 0,983 | 0,998 | 0,878 | 0,965 | 0,087 |
| Y = Xε | 0,892 | 0,811 | 0,938 | 0,950 | 0,957 | 0,991 | 0,664 |
| Diamond | 0,473 | 0,259 | 0,390 | 0,360 | 0,548 | 0,665 | 0,041 |

Niveau (indépendance) :

| Modèle | L1 article | L1 `c = 1` | L1 LOO | L1 permutation |
|---|---|---|---|---|
| IndNorm | 0,023 | 0,010 | 0,021 | 0,046 |
| Y = Xε (marges) | 0,025 | 0,006 | 0,010 | 0,057 |
| W | 0,058 | 0,039 | 0,039 | 0,046 |
| Parabola | 0,041 | 0,037 | 0,027 | 0,049 |
| 2 Parabolas | 0,032 | 0,030 | 0,036 | 0,046 |
| Circle | 0,055 | 0,035 | 0,047 | 0,046 |
| Diamond | 0,033 | 0,029 | 0,022 | 0,044 |
| 4 Clouds | 0,055 | 0,047 | 0,088 | 0,051 |

### Fenêtre choisie par la méthode combinatoire (Section 5)

Même protocole (n = 50, 1000 répétitions), fenêtre choisie sur chaque
échantillon par `select_bandwidths_combinatorial` :

| Modèle | Niveau : article | `c = 1` | combinatoire | Puissance : article | `c = 1` | combinatoire |
|---|---|---|---|---|---|---|
| IndNorm | 0,023 | 0,010 | 0,014 | | | |
| W | 0,058 | 0,039 | 0,039 | 1 | 1,000 | 0,988 |
| Parabola | 0,041 | 0,037 | 0,017 | 0,972 | 0,835 | 0,939 |
| 2 Parabolas | 0,032 | 0,030 | 0,048 | 0,996 | 1,000 | 0,989 |
| Circle | 0,055 | 0,035 | 0,040 | 1 | 0,998 | 0,990 |
| Y = Xε | 0,025 | 0,006 | 0,011 | 0,892 | 0,811 | 0,820 |
| Diamond | 0,033 | 0,029 | 0,011 | 0,473 | 0,259 | 0,325 |
| 4 Clouds | 0,055 | 0,047 | 0,042 | | | |

* **Le niveau reste sous 5 % sur tous les modèles**, contrairement au
  critère leave-one-out : la méthode estime la densité, elle ne cherche pas
  à rendre la statistique grande.
* **La puissance se rapproche de celle de l'article là où `c = 1` était en
  retard** (Parabola : 0,939 contre 0,835 ; Diamond : 0,325 contre 0,259),
  au prix d'un ou deux points sur W, 2 Parabolas et Circle. Il reste un
  écart sur Diamond et Y = Xε : les réglages de la méthode (fenêtres
  candidates, taille du sous-échantillon) ne sont pas publiés.
* **Le gain est net pour une dépendance globale** (réglage (v),
  corrélation gaussienne, n = 100) : à ρ = 0,4 la puissance passe de 0,195
  à 0,738, au niveau de HSIC (0,764). La méthode y choisit des fenêtres
  plus larges.

![Courbes de puissance](figures/power.png)

* **Les puissances de l'article sont retrouvées** sur W, Parabola,
  2 Parabolas, Circle et Y = Xε. Sur Diamond, le test est moins puissant
  ici (0,26 à 0,41 contre 0,473) ; la fenêtre explique une partie de
  l'écart (voir la méthode combinatoire ci-dessous).
* **Les tests concurrents retrouvent les valeurs de l'article** à quelques
  points près (distance covariance sur W : 0,915 contre 0,915 ; sur Circle :
  0,087 contre 0,076 ; HHG sur Diamond : 0,665 contre 0,643). Cet accord
  demande de tirer la variable latente des exemples de Heller et al.
  uniformément, comme le font Fan et al. (2017) que l'article suit, et non
  sur la grille régulière du paquet `HHG` (qui donne 0,75 et 0).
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
* **« 4 Clouds, No » : une conjecture qui retrouve la ligne de l'article.**
  C'est un exemple *indépendant* dans le paquet R `HHG` comme dans Fan et
  al. (2017), et tous les tests y rejettent à environ 5 %. L'article
  rapporte pourtant une puissance de 1 sur une ligne « dépendante » dont la
  définition n'est publiée nulle part. En ajoutant le même bruit aux deux
  coordonnées, on retrouve ses quatre colonnes comparables : L1 1,000
  (article : 1), HHG 1,000 (1), distance covariance 0,092 (0,086), HSIC
  0,085 (0,092). À confirmer auprès des auteurs.
* **Le réglage (v) de l'article (corrélation gaussienne, n = 100) est
  défavorable au test L1, ici comme dans l'article** : à ρ = 0,4, la
  distance covariance rejette dans 97 % des cas, HSIC dans 76 %, le test
  L1 dans 20 % (32 % par permutation). Une dépendance linéaire et globale
  n'est pas le terrain d'un test local (`results/power_gaussian.csv`).
* **Annexe — la fenêtre leave-one-out du preprint est libérale sur
  certains modèles** (9 % sur 4 Clouds, 9 % sur le disque à θ = 0,
  n = 200) : elle choisit la fenêtre qui rend la statistique grande. Les
  auteurs l'ont remplacée par la méthode combinatoire dans la version
  publiée.
* **Face au test L1 sur histogramme de Gretton et Györfi (2010)** (ajout,
  hors article), le test à noyau est nettement plus puissant avec les
  règles asymptotiques publiées, même en donnant à l'ancien test son
  meilleur découpage : 0,81 contre 0,27 sur Y = Xε, 0,84 contre 0,41 sur
  Parabola, 0,84 contre 0,36 sur le sinusoïdal de fréquence 3. À calibration
  égale (permutation), il reste devant sur Y = Xε et Diamond, et de peu
  ailleurs. La règle de 2010 a un niveau de 0,1 à 0,8 %, et le bon
  découpage change d'un modèle à l'autre.
* **En dimension 3** (au-delà de l'article), la règle asymptotique avec
  `c = 1` ne rejette jamais à n = 100 ; avec `c = 2` ou par permutation, le
  test détecte une dépendance mutuelle entre trois variables indépendantes
  deux à deux (puissance 0,96 à 0,99).
* **Avec quatre et six coordonnées** (deux vecteurs de dimension 2 ou 3,
  n = 100, intégration par Monte-Carlo), le test L1 par permutation
  détecte une dépendance radiale dans 91 à 100 % des cas, comme HSIC
  (99,5 %) et mieux que la distance covariance (78 %), pour un niveau de
  4,5 à 9 % (200 répétitions). La règle asymptotique tient encore avec
  quatre coordonnées et `c = 3` (niveau 0,5 %, puissance 97 %), mais ne
  rejette plus jamais avec six : `T_n` vaut −4,4 en moyenne sous
  l'indépendance. Un test par permutation coûte alors 2 à 5 secondes.

![Convergence de T_n](figures/convergence.png)

Le détail est dans `notebooks/demo.ipynb`.

## Preuve de concept sur données réelles

Jeu de données Tecator (échantillons de viande : teneurs en eau, gras,
protéines et spectre d'absorbance). Un modèle de régression est adéquat si
ses résidus sont indépendants des covariables ; pour un modèle linéaire, la
corrélation de Pearson vaut zéro par construction et ne peut rien dire.

Le fichier a 215 lignes, dont 37 répètent un échantillon déjà présent.
L'analyse porte sur les 178 échantillons distincts.

p-valeurs sur l'échantillon complet (n = 178, 999 permutations). « L1
histogramme » est le test L1 antérieur de Gretton et Györfi (2010), avec 4
intervalles par coordonnée ; « L1 noyau » celui de l'article ; tous deux
avec leur règle asymptotique :

| Modèle testé | Pearson | Spearman | dCov | HSIC | HHG | L1 histogramme (2010) | L1 noyau (article) | L1 noyau, permutation |
|---|---|---|---|---|---|---|---|---|
| M1 : protéines ~ gras (résidus contre gras) | 1,000 | 0,523 | 0,270 | 0,064 | 0,008 | 0,895 | 0,061 | 0,026 |
| M3 : eau / (100 − gras) constant | 0,401 | 0,619 | 0,479 | 0,728 | 0,162 | 0,954 | 0,301 | 0,196 |
| M4 : gras ~ 5 composantes du spectre | 1,000 | < 0,001 | 0,001 | 0,001 | 0,001 | < 0,001 | < 0,001 | 0,001 |

![Fréquence de rejet par sous-échantillonnage](figures/poc_subsampling.png)

* **Un modèle est accepté** : M3 (la partie non grasse a une teneur en eau
  constante) n'est rejeté par aucun test. Sur des sous-échantillons, le
  test L1 le rejette dans 0 à 2,5 % des cas (4,5 à 7 % par permutation).
* **Les modèles spectraux sont rejetés nettement** (M4 : `T_n = 8,1`), ce
  que Pearson ne peut pas voir.
* **Sur M1, HHG est plus sensible que le test L1** : il détecte la
  dispersion non homogène des résidus dans 95,5 % des sous-échantillons de
  taille 150, contre 48,5 % pour le test L1 par permutation et 23 % avec
  sa règle asymptotique. La distance covariance ne la détecte jamais.
* **Bloc vectoriel** (résidus de M4 contre deux composantes du spectre) :
  le test L1 est le meilleur, 100 % de rejets sur des sous-échantillons de
  taille 100 (HHG et HSIC : 87,5 %).
* La règle asymptotique donne une p-valeur en 5 millisecondes, sans
  rééchantillonnage (HHG : 5 secondes avec 999 permutations) ; elle est
  prudente (1 à 1,5 % de rejets dans les contrôles négatifs).
* **Les tests locaux sont sensibles aux observations répétées.** Sur les
  215 lignes, le test L1 et HHG rejettent M3 (`T_n` passe de 0,5 à 4,5) ;
  la distance covariance et HSIC bougent peu. Une première version de
  cette étude gardait les lignes répétées et concluait à tort au rejet de
  M3.

Limites : un seul jeu de données, des teneurs arrondies (ex æquo). Le
détail et les réserves sont dans `notebooks/poc_tecator.ipynb`.

### Second jeu de données : Engel (1857)

Revenu et dépense alimentaire de 232 ménages belges, l'exemple classique
d'hétéroscédasticité. p-valeurs sur l'échantillon complet :

| Modèle testé | dCov | HSIC | HHG | L1 histogramme (2010) | L1 noyau (article) | L1 noyau, permutation |
|---|---|---|---|---|---|---|
| E1 : dépense ~ revenu | 0,001 | 0,001 | 0,001 | < 0,001 | < 0,001 | 0,001 |
| E2 : log dépense ~ log revenu | 0,155 | 0,123 | 0,040 | 0,965 | 0,496 | 0,362 |
| E4 : part de l'alimentation ~ log revenu | 0,618 | 0,423 | 0,435 | 0,993 | 0,552 | 0,383 |

* Le test L1 rejette le modèle en niveaux (`T_n = 7,0`) et accepte les
  modèles transformés, comme les autres tests ; seul HHG rejette de peu
  le modèle log-log.
* **Sur ce défaut, global, le test L1 n'est pas le plus sensible** : avec
  40 ménages, HHG le détecte dans 88 % des cas, HSIC 81 %, la distance
  covariance 70,5 %, le test L1 58,5 % (permutation) et 39 % (règle
  asymptotique). L'écart disparaît vers 150 ménages.
* Les deux jeux de données disent la même chose que les simulations : le
  test L1 est en avance sur les dépendances locales ou oscillantes et sur
  les blocs vectoriels, en retard sur les dépendances globales.

Détail dans `notebooks/poc_engel.ipynb`.

## Reproduire

```bash
pip install -e ".[experiments,dev]"
pytest                                  # tests unitaires
ruff check . && ruff format --check . && pycodestyle --max-line-length=79 src tests scripts
python scripts/run_simulations.py --workers 4      # étude complète
python scripts/run_simulations.py --only table1    # une seule expérience
python scripts/run_simulations.py --quick --out /tmp/essai   # essai rapide
python scripts/run_poc_tecator.py --workers 4      # preuve de concept (Tecator)
python scripts/run_poc_engel.py --workers 4        # seconde preuve de concept (Engel)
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
