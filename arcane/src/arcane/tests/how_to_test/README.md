# Comment écrire un test Arcane simple


## Les dossiers utiles

Deux dossiers sont utiles pour écrire un test :
- `arcane/src/arcane/tests`,
- `arcane/tests`.

`arcane/src/arcane/tests` contient les fichiers sources et AXL décrivant le test. Il peut y avoir des sous-dossiers
pour trier un peu tous les tests.

`arcane/tests` contient les jeux de données des tests. Idem pour les sous-dossiers.

Si utilisation de sous-dossiers, il doit avoir le même nom dans `arcane/src/arcane/tests` et `arcane/tests`.
Exemple pour le sous-dossier `cartesianmesh`:

- `arcane/src/arcane/tests/cartesianmesh/DynamicCircleAMRModule.cc`,
- `arcane/src/arcane/tests/cartesianmesh/DynamicCircleAMR.axl`,
- `arcane/tests/cartesianmesh/testDynamicCircleAMR-1.arc`,
- `arcane/tests/cartesianmesh/testDynamicCircleAMR-2.arc`



## Les fichiers utiles

Pour ajouter un test, il faudra modifier ces fichiers :
- `arcane/src/arcane/tests/tests.cmake`,
- `arcane/src/arcane/tests/srcs.cmake`.

Si utilisation d'un sous-dossier :
- `arcane/src/arcane/tests/<sous-dossier>/tests.cmake`,
- `arcane/src/arcane/tests/<sous-dossier>/srcs.cmake`.

`arcane/src/arcane/tests/tests.cmake` contient la liste de tous les tests à lancer (les `add_test()`).
`arcane/src/arcane/tests/srcs.cmake` contient la liste des sources des tests à compiler.

Un test est généralement composé d'au moins trois fichiers :
- Un fichier source `.cc`,
- Un fichier AXL `.axl`,
- Un jeu de données `.arc`.



## Nom des tests

Un nom de test doit illuster (un minimum) la fonctionnalité testée.

Prenons comme nom `MeshCut` pour tester la fonction de découpe du maillage.

- Le fichier `.cc` sera nommé `MeshCutModule.cc`,
- Le fichier `.axl` sera nommé `MeshCut.axl`,
- Le fichier `.arc` sera nommé `testMeshCut-1.arc` (le `1` correspondant au numéro de variant du test).



## Création d'un test sans sous-dossier


### 1. Ajouter un module de test

Vous pouvez partir des fichiers du dossier `how_to_test` :

- Copiez les fichiers `HowToTest.axl` et `HowToTestModule.cc` dans le dossier `arcane/src/arcane/tests`,
- Renommez-les comme vous voulez (disons `MyTest.axl` et `MyTestModule.cc`),
- Dans ces deux fichiers, remplacez `HowToTest` par `MyTest` (en conservant la casse d'origine pour
  `ARCANE_REGISTER_MODULE_HOWTOTEST`).

Pour dire à CMake de compiler le module :
- Allez dans `arcane/src/arcane/tests/srcs.cmake`,
- Ajoutez le fichier `MyTestModule.cc` dans le tableau CMake `ARCANE_SOURCES`,
- Ajoutez le fichier `MyTest.axl` dans le tableau CMake `AXL_FILES` (sans l'extension `.axl`).

Normalement, Arcane compile.



### 2. Ajouter un jeu de données pour lancer le test

Pour le jeu de données, allez ici : `arcane/tests` puis :

- Copiez le fichier `testHowToTest-1.arc` dans le dossier `arcane/tests`,
- Renommez-le comme vous voulez (disons `testMyTest-1.arc`),
- Remplacez `HowToTest` par `MyTest` et `how-to-test` par `my-test`.



### 3. Ajouter le test dans la liste de tests

Pour pouvoir lancer le test avec CTest, il est nécessaire de modifier le fichier `arcane/src/arcane/tests/tests.cmake` :

- Allez dans `arcane/src/arcane/tests/tests.cmake`, tout en bas.


Pour ajouter un test séquentiel, il faut utiliser la macro `arcane_add_test_sequential`. Cette macro prend en argument :

- Le nom du test qui apparaitra dans CTest,
- Le nom du fichier de jeu de données `.arc`.

À noter que la macro localise l'emplacement exacte du test grâce à la variable `ARCANE_TEST_CASEPATH` définit à la
première ligne du fichier.



Pour ajouter un test parallel MPI, il faut utiliser la macro `arcane_add_test_parallel`. Cette macro prend en argument :

- Le nom du test qui apparaitra dans CTest,
- Le nom du fichier de jeu de données `.arc`,
- Le nombre de processus à lancer (= nombre de sous-domaines).


Pour ajouter un test parallel avec sous-domaines en mémoire partagée, il faut utiliser la macro
`arcane_add_test_parallel_thread`. Cette macro prend en argument :

- Le nom du test qui apparaitra dans CTest,
- Le nom du fichier de jeu de données `.arc`,
- Le nombre de threads à lancer (= nombre de sous-domaines).



Pour ajouter un test parallel hybride MPI/sous-domaines en mémoire partagée, il faut utiliser la macro
`arcane_add_test_parallel_mpithread`. Cette macro prend en argument :

- Le nom du test qui apparaitra dans CTest,
- Le nom du fichier de jeu de données `.arc`,
- Le nombre de processus à lancer.
- Le nombre de threads à lancer par processus.
- (nombre de sous-domaines = nombre de processus à lancer * nombre de threads à lancer par processus)





Pour ajouter un test séquentiel et un test MPI 4 processus, il faut utiliser la macro `arcane_add_test`. Cette macro
prend en argument :

- Le nom du test qui apparaitra dans CTest,
- Le nom du fichier de jeu de données `.arc`.
