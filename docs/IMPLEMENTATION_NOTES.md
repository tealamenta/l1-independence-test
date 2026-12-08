# Notes d'implémentation

Ce document relie chaque formule de l'article au code, et liste les points
que l'article ne précise pas, avec le choix fait ici. Il est écrit pour
qu'un lecteur puisse vérifier l'implémentation ligne par ligne.

Référence : N.-E. Berrahou, S. Bouzebda et L. Douge (2025), *A nonparametric
distribution-free test of independence among continuous random vectors based
on L1-norm*, Bernoulli 31(2), 1325-1350,
[doi:10.3150/24-BEJ1772](https://doi.org/10.3150/24-BEJ1772).

**Version suivie.** Les numéros de sections, théorèmes et remarques sont
ceux de la version finale, lue dans arXiv:2105.02164v3 (avril 2024, version
soumise à Bernoulli). Les versions v1-v2 de 2021 (Berrahou et Douge, *A
nonparametric test of independence based on L1-error*) ont une autre
numérotation, un autre choix de fenêtre et d'autres valeurs dans le
Tableau 1 ; ce qui en vient est signalé comme « preprint de 2021 ». Le PDF
de la revue et son supplément n'ont pas été relus : ils peuvent différer à
la marge de la v3.

## 1. Correspondance formules → code

| Article | Formule | Code |
|---|---|---|
| Sect. 2 | `f_n(x) = (n h^d)^-1 Σ_i Π_l K_l((x_l - X_i^l)/h)` | `core.l1_components`, variable `joint` |
| Sect. 2 | `f_{n,l}(x_l) = (n h^{d_l})^-1 Σ_i K_l((x_l - X_i^l)/h)` | `product` (produit des marginales) |
| Sect. 2, (2.1) ; Sect. 3 | `V_n(C) = ∫_C |f_n - Π_l f_{n,l}|` | `v_n` |
| Rem. 2.1 | fenêtre vectorielle `h_n = (h^(1), ..., h^(d))`, `h^d` remplacé par `Π_k h^(k)` | `bandwidths` |
| Sect. 3 | `v̂_{n,l} = (n h^{2 d_l})^-1 Σ_i K_l^2(·)` | `v_hat` |
| Sect. 3 | `g_{n,l} = (n (n-1) h^{2 d_l})^-1 Σ_{i≠j} K_l(·) K_l(·)` | `g_hat` |
| Sect. 3 | `L̂_n = Π v̂_l - Σ_l v̂_l Π_{j≠l} g_j + (p-1) Π g_l` | `l_hat` |
| Sect. 3, (3.1) | `a_n(C) = E|Z| ∫_C sqrt(L̂_n)`, `E|Z| = sqrt(2/π)` | `a_n` |
| Th. 3.1, Rem. 3.1 | `σ² = K̃ ∫ φ(ρ(t)) dt`, `φ(r) = (2/π)(r arcsin r + sqrt(1-r²) - 1)` | `variance.sigma_squared_uniform`, `variance.phi` |
| Sect. 3 | `T_n(C) = (sqrt(n) V_n(C) - a_n(C)) / σ` | `statistic` |
| Th. 3.2 | rejeter si `T_n > z_{1-α}` | `l1_independence_test(method="asymptotic")` |
| Sect. 6 | noyau uniforme `1{|u| ≤ 1/2}` ; `C = Π_k [min X_k - h_k/2, max X_k + h_k/2]` | `core._cells`, `core._grid` |
| Sect. 5 | fenêtre par la méthode combinatoire de Devroye et Lugosi (2001) | `combinatorial.select_bandwidths_combinatorial` |
| preprint 2021, Sect. 3.1 (annexe) | critère leave-one-out pour la fenêtre | `bandwidth.select_bandwidths_loo` |

Non implémentés non plus : les alternatives locales (Section 4, résultat
théorique) et les variantes pondérées ou `L_q` de la Remarque 3.3.

## 2. Calcul exact des intégrales

Avec le noyau uniforme `K(u) = 1{|u| ≤ 1/2}` (Section 6 de l'article) et une
fenêtre par coordonnée, tous les estimateurs sont constants par morceaux sur
la grille formée par les points `X_ik ± h_k / 2`. Les intégrales `V_n` et
`a_n` sont donc des sommes finies exactes sur les cellules de cette grille,
sans quadrature numérique ni erreur de discrétisation.

Pour le noyau indicateur, `K² = K`, donc `Σ_i K_i² = c` et
`Σ_{i≠j} K_i K_j = c (c - 1)`, où `c` est le nombre de points dont la fenêtre
contient la cellule.

Le nombre `c` est obtenu pour toutes les cellules à la fois : la fenêtre de
chaque observation est un pavé de cellules, on ajoute `±1` à ses `2^d` coins
puis on prend les sommes cumulées le long de chaque axe. Le coût est
proportionnel au nombre de cellules, `(2n)^d` au plus.

### Au-delà de trois coordonnées : Monte-Carlo pour `V_n`

La grille jointe devient trop grande dès `d = 3` et `n > 130`. L'option
`integration="monte_carlo"` (ajout, hors article) s'en passe :

* **`V_n`.** Sur le pavé `C`, `f_n` et `g = Π_l f_{n,l}` sont deux densités
  d'intégrale 1, donc `V_n = 2 E[(1 − g(Y)/f_n(Y))₊]` pour `Y` tiré selon
  `f_n`, c'est-à-dire une observation plus un décalage uniforme dans sa
  fenêtre. Le terme est borné entre 0 et 1 et le rapport `g/f_n` ne
  demande que des comptages : `Π_l c_l / (n^{p-1} c)`. Les mêmes décalages
  sont appliqués à chaque observation (échantillonnage stratifié), 1000
  par défaut, et l'erreur-type qui en résulte sur `T_n` est renvoyée
  (`mc_standard_error`, de l'ordre de 0,03 à 0,04 pour `n` entre 60 et
  80).
* **`a_n` reste exact.** `L̂_n` ne dépend du point que par le nombre de
  fenêtres de chaque bloc qui le contiennent. Pour chaque bloc, le volume
  de la région où ce nombre vaut `k` se lit sur la grille du bloc seul
  (`(2n)^{d_l}` cellules), et `a_n` est une somme finie sur les
  combinaisons de comptages. Quand ces combinaisons dépassent deux
  millions (quatre blocs ou plus), la somme est elle-même estimée par
  tirages, avec une densité produit proportionnelle à `Π_l √v̂_l` : le
  terme à moyenner est entre 0 et 1 et varie peu.
* **Permutation.** Les mêmes décalages servent pour l'échantillon observé
  et pour chaque échantillon permuté.
* **Limite.** Chaque bloc doit avoir au plus 3 coordonnées (sa propre
  grille doit tenir en mémoire).

`tests/test_monte_carlo.py` vérifie que `a_n` coïncide avec le calcul sur
grille, et que `T_n` s'en écarte de moins de 4 erreurs-types, pour
`dims = (1, 1)`, `(2, 1)` et `(1, 1, 1)`.

Contrôles (dans `tests/test_core.py`) :

* `test_exact_integrals_match_brute_force_grid` recalcule `V_n` et `a_n`
  directement à partir des définitions de l'article, point par point, sur
  une grille fine de 500 × 500 ;
* `test_exact_integrals_with_three_coordinates` fait le même calcul, exact
  cette fois (au centre de chaque cellule), pour `dims = (1, 1, 1)`,
  `(2, 1)` et `(1, 2)` : il couvre le terme `(p - 1) Π g` et les blocs de
  dimension 2 ;
* `test_asymptotic_calibration_on_uniform_data` vérifie que `T_n` est proche
  d'une loi `N(0, 1)` sur des données uniformes (n = 200).

## 3. Calcul de σ²

Pour le noyau uniforme, `||K||_2² = 1` et `ρ(t) = Π_k (1 - |t_k|)` sur
`[-1, 1]^d`. Comme `φ(0) = 0`, intégrer sur le support de `ρ` revient à
intégrer sur la boule unité de la norme sup. Par symétrie,

    σ² = 2^d ∫_{[0,1]^d} φ(v_1 ··· v_d) dv.

Le produit `W` de `d` variables uniformes indépendantes a pour densité
`(-log w)^{d-1} / (d-1)!`, ce qui ramène l'intégrale à une seule dimension.

Contrôles (dans `tests/test_variance.py`) :

* `d = 1` : forme fermée `σ² = 3/2 - 4/π ≈ 0,2268` ;
* `d = 2, 3` : accord avec une quadrature de Gauss-Legendre directe en
  dimension `d` ;
* `φ(r)` : accord avec la covariance de Monte-Carlo
  `Cov(|sqrt(1-r²) Z1 + r Z2|, |Z2|)` ;
* `φ(1) = 1 - 2/π = Var|Z|`.

## 4. Ce que l'article fixe, ce qu'il laisse ouvert, et les choix faits ici

1. **Noyau, ensemble `C`, fenêtre vectorielle : ce sont les choix de
   l'article.** Dans la Section 6, les auteurs utilisent le noyau uniforme,
   une fenêtre par coordonnée (Remarque 2.1) et estiment `C` par le pavé
   `Π_k [min X_k - h_k/2, max X_k + h_k/2]`, celui du code. Sur ce pavé,
   `∫ f_{n,l} = 1` exactement et `V_n(C) = V_n`.
2. **Intégration.** Les auteurs intègrent numériquement (algorithme `suave`
   du paquet R `cubature`, code R non publié). Ici l'intégrale est exacte,
   ou estimée par Monte-Carlo avec son erreur-type au-delà de trois
   coordonnées (section 2).
3. **Fenêtre par défaut.** `h_k = c · s_k · n^{-1/(3d+1)}` avec `s_k`
   l'écart-type empirique et `c = 1` : le taux vérifie les conditions du
   Théorème 3.1 (Remarque 3.1 : tout taux `n^{-ϑ}` avec `0 < ϑ < 1/(3d)`),
   et le choix rend le test invariant par changement d'échelle de chaque
   coordonnée (testé).
4. **Fenêtre par la méthode combinatoire (Section 5).** L'article choisit
   le vecteur de fenêtres par l'estimateur de distance minimale de Devroye
   et Lugosi (2001, chap. 10), appliqué à la densité jointe, sans donner
   ses réglages (ensemble des fenêtres candidates, taille `m` du
   sous-échantillon). `combinatorial.py` l'implémente avec les choix
   suivants :
   * candidates : `c · s_k · n^{-1/(3d+1)}` pour `c` dans
     {0,5 ; 0,75 ; 1 ; 1,25 ; 1,5 ; 2 ; 2,5 ; 3 ; 4 ; 5 ; 6 ; 8}. La grille
     va jusqu'à 8 parce qu'avec une borne à 2,5 ou 4 le minimum du critère
     était atteint au bord sur les données normales ;
   * les `n - m` premières lignes donnent les estimateurs, les `m = n/2`
     dernières la mesure empirique `μ_m` ;
   * la classe de Yatracos est formée des ensembles `{f_a > f_b}` pour
     tous les couples de candidates, et l'on retient la candidate qui
     minimise `Δ_θ = sup_A |∫_A f_θ − μ_m(A)|` ;
   * `∫_A f_θ` est calculée exactement (les estimateurs sont constants sur
     les cellules de la grille commune à toutes les candidates) tant que
     cette grille a moins de 4 millions de cellules ; au-delà (par exemple
     `d = 2`, `n = 200`, ou `d = 3`), c'est la probabilité de `A` sous
     `f_θ`, estimée par 4000 tirages de `f_θ`. Les deux calculs
     s'accordent à 0,03 près sur le critère (testé) ;
   * la constante choisie sur `n - m` points est ensuite appliquée à
     l'échantillon entier.

   Avec ces choix la méthode retient des fenêtres plus larges que `c = 1`
   sur les données lisses (le plus souvent `c` entre 2,5 et 5 sur IndNorm
   à `n = 50`) et plus étroites quand la structure est fine (`c` entre 1
   et 2 sur Circle). Comme elle estime la densité jointe, la fenêtre
   dépend de la loi jointe ; contrairement au critère leave-one-out, elle
   ne cherche pas à rendre la statistique grande, et le niveau reste sous
   5 % sur tous les modèles indépendants de l'étude
   (`results/combinatorial.csv`). Ces réglages n'étant pas ceux, inconnus,
   des auteurs, les valeurs obtenues ne sont pas une reproduction à
   l'identique de leur colonne `L1`.
5. **Annexe — critère leave-one-out du preprint de 2021.** Le module
   `bandwidth.py` implémente le critère de la Section 3.1 des versions
   v1-v2, absent de la version publiée. Le preprint impose plus de 10 et
   moins de `n - 1` voisins pour chaque observation, ce qui est impossible
   pour les points extrêmes d'un échantillon. La contrainte est appliquée
   point par point, sur la fenêtre du noyau : les observations qui ne la
   vérifient pas sont exclues du critère, et une fenêtre est admissible si
   au moins la moitié des observations la vérifient. La grille de recherche
   (`c` de 0,5 à 3 par pas de 0,1) est un choix d'implémentation. Par défaut
   la constante est commune à toutes les coordonnées ; avec
   `per_coordinate=True`, on part de la meilleure constante commune puis on
   optimise la constante de chaque coordonnée à tour de rôle. L'étude compte
   les échantillons sans fenêtre admissible (colonne `fallbacks`) : il n'y
   en a aucun.
6. **Valeurs négatives de `L̂_n`.** `L̂_n` estime une variance mais peut être
   négatif à distance finie ; il est tronqué à 0 avant la racine carrée.
7. **Facteur `Π_l ∫_{C_l} f_l` dans la variance.** Les lemmes techniques
   font apparaître ce facteur sur un ensemble borné (version publiée :
   Lemme B.6 et éq. (B.36) ; preprint de 2021 : Lemmes 6 et 11), et la
   statistique `T_n` l'omet. Il tend vers 1 quand l'ensemble grandit (preuve
   du Théorème 3.1) ; avec le pavé ci-dessus, il vaut 1 pour les
   estimateurs.
8. **Lignes « Indep = Yes » du Tableau 1.** L'article suit Fan et al.
   (2017), qui disent seulement simuler des données indépendantes « en
   gardant les mêmes lois marginales ». Ici `X` vient d'un échantillon du
   modèle et `Y` d'un second échantillon indépendant, dont les valeurs sont
   mélangées.

## 5. Ajout par rapport à l'article : calibration par permutation

`method="permutation"` calcule la même statistique `T_n` sur des échantillons
où les lignes de chaque bloc (sauf le premier) sont permutées
indépendamment, et renvoie `p = (1 + #{T* ≥ T}) / (1 + B)`. Sous
l'indépendance, ce test a un niveau exact à distance finie, à condition que
les fenêtres ne dépendent que des lois marginales (c'est le cas de la règle
par défaut, mais pas de la fenêtre leave-one-out, qui dépend de la loi
jointe). Cette option n'est pas dans l'article ; elle est fournie comme
référence pour juger la calibration asymptotique.

Les estimateurs marginaux et le centrage `a_n` ne dépendent pas de
l'appariement des blocs : ils sont calculés une fois, et seul l'estimateur
joint est recalculé pour chaque permutation.

## 6. Modèles de simulation

* Section 6 de l'article (`models.py`) : IndNorm, `X2 = X1 Z`, sinusoïdal
  (ii), disque (iii), hétéroscédastique (iv) et corrélation gaussienne
  (v, n = 100).
* Exemples de Heller, Heller et Gorfine (2013) du Tableau 1 : 4 Clouds, W,
  Parabola, 2 Parabolas, Circle, Diamond, transcrits de la fonction
  `hhg.example.datagen` du paquet R `HHG`. L'article dit suivre aussi Fan
  et al. (2017), qui corrigent ces exemples (leur note 1) : la variable
  latente `x` y est tirée uniformément sur `[-1, 1]` au lieu d'être une
  grille régulière. C'est le choix par défaut ici (`grid=True` redonne la
  grille de `HHG`). Ce choix est confirmé par les chiffres : avec le
  tirage uniforme, la distance covariance retrouve les valeurs de
  l'article sur W et Circle, ce qu'elle ne fait pas avec la grille (voir
  le notebook, section 4).
* **« 4 Clouds, No » : une conjecture.** Dans le paquet `HHG` comme dans
  Fan et al. (2017, Tableau 3, une seule ligne « 4 indep. clouds »), c'est
  un exemple où `X` et `Y` sont indépendantes. L'article rapporte pourtant
  une ligne « 4 Clouds, No » (puissance 1 pour L1, L2, HHG et Mintav ;
  0,09 pour dHSIC et Dcov) dont la définition n'est donnée nulle part.
  Ce profil — détection certaine par les tests locaux, corrélation
  faible — est celui d'un même bruit ajouté aux deux coordonnées
  (`four_clouds(shared_noise=True)`, corrélation 0,1). Avec ce modèle,
  `results/four_clouds.csv` donne : L1 1,000 (article 1) ; HHG 1,000 (1) ;
  distance covariance 0,092 (0,086) ; HSIC 0,085 (0,092). Les quatre
  colonnes comparables sont retrouvées, mais cela reste une conjecture
  tant que les auteurs ne l'ont pas confirmée.
* Les deux modèles GEV ne sont pas implémentés : l'article et Fan et al.
  (2017) donnent leur structure (`X1 = W + N1`, `X2 = X1 + T + N2` ;
  `X1 = W + N1`, `X2 = 3W + N2`) mais pas les paramètres des lois de
  Weibull et de Fréchet, absents aussi du paquet R `IndependenceTests`.
  Les deux textes diffèrent en outre sur le bruit du second modèle
  (`N(0, 2²)` chez Fan et al.).
* Au-delà de l'article, `radial_noise_vector` (`dims = (d, d)`) et deux
  modèles à trois coordonnées :
  `radial_noise` (`dims = (2, 1)`) et `pairwise_independent_triple`
  (`dims = (1, 1, 1)`, variables indépendantes deux à deux mais pas
  mutuellement).

## 7. Tests concurrents

Distance covariance (paquet `dcor`), HSIC (noyaux gaussiens, heuristique de
la médiane) et HHG (somme des khi-deux de Heller et al., distances
euclidiennes, comme `hhg.test` du paquet R). La statistique HHG est codée
ici en `O(n² log n)` avec un arbre de Fenwick, compilée par `numba`, et
vérifiée contre sa définition (y compris avec des ex æquo). Tous sont
calibrés par permutation.

Le test L1 sur histogramme de Gretton et Györfi (2010, JMLR 11) est ajouté
comme point de comparaison historique : c'est le test L1 antérieur dont
l'article dit reprendre les problèmes ouverts, mais il ne figure pas dans
son Tableau 1. Statistique `L_n = Σ |ν_n(A×B) - μ_n1(A) μ_n2(B)|` sur une
partition produit ; règle asymptotique de leur Corollaire 4, `L_n >
sqrt(2/π) sqrt(m m'/n) + σ Φ^{-1}(1-α)/sqrt(n)` avec `σ² = 1 - 2/π`, dont
le centrage est une borne supérieure (d'où un niveau très inférieur à 5 %).
Les cellules sont équiprobables, 4 intervalles par coordonnée, comme dans
la plupart de leurs expériences ; ce découpage par coordonnée et par
quantiles empiriques est un choix d'implémentation.

L'article compare aussi le test `L2` de
Rosenblatt, Mintav et les mesures `R_n`, `S_n`, `Q*_n` de Jin et Matteson ;
ils ne sont pas implémentés.

## 8. Protocole de l'étude

Comme dans la Section 6 de l'article : Tableau 1 à n = 50, niveau 5 %, 1000
répétitions, 199 permutations (200 dans l'article). Exceptions, pour le
temps de calcul : l'expérience à trois coordonnées (300 répétitions ;
permutation à n = 50, 100 répétitions, 99 permutations) et HHG, calculé
pour le Tableau 1 seulement.

## 9. Ce que l'étude apprend sur la calibration asymptotique

* Sur des données uniformes, `T_n` est centré, son écart-type vaut 0,82 à
  0,94 pour n de 50 à 800, et le niveau est de 4 à 5 % (pour `c ≤ 1,5`).
* Sur des données normales, l'écart-type passe de 0,75 (n = 50) à 0,90
  (n = 800) et le niveau reste entre 1 et 4 %. L'article observe le même
  phénomène : son Tableau 1 donne un niveau de 0,023 sur IndNorm et de
  0,025 sur `X2 = X1 Z` indépendant. Avec `c = 1` s'ajoute un
  biais négatif (moyenne de `T_n` de -0,15 à -0,37) qui ne diminue pas
  jusqu'à n = 800 : dans les queues, les cellules contiennent trop peu de
  points pour l'approximation normale, et `a_n` surestime `sqrt(n) E V_n`.
  Rogner l'ensemble `C` au centre de la distribution supprime ce biais
  (essai hors étude), au prix du facteur du point 4.6.
* En dimension 3 et n = 100, ce biais domine avec `c = 1` (moyenne de `T_n`
  de -2 à -10) : il faut une fenêtre plus large (`c = 2`) ou la calibration
  par permutation.
