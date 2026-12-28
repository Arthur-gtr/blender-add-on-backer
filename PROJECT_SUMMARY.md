# TurboBake — Résumé Technique Complet du Projet

**TurboBake** est un moteur de **GPU Texture Baking haute performance** écrit en **C++20 / Vulkan 1.2+ Compute**, accompagné d'une **extension Blender 4.2+** ultra-légère (`ctypes` + NumPy), conçu pour remplacer le baking lent de Blender/Cycles par un moteur asynchrone, non-bloquant, cross-platform (Windows x64 / Linux x64, prêt pour macOS/MoltenVK) et packagé automatiquement via CI/CD.

Tous les jalons de la feuille de route (**Jalon 0 -> Jalon 3 / V2 Pro**) ont été implémentés, compilés sans warning (`-Werror`) et validés localement sur GPU matériel (**NVIDIA GeForce RTX 4060 Laptop GPU** avec **Vulkan Validation Layers** actifs) ainsi que sur driver logiciel (**Mesa Lavapipe**).

---

## 1. Architecture globale du monorepo

Le projet est strictement découpé en **4 composants indépendants** plus l'outillage de build/packaging et la CI/CD :

```mermaid
flowchart LR
    subgraph Blender["blender_addon/ (Python bpy + NumPy)"]
        UI["ui.py<br/>Panneau N, Live Preview,<br/>Virtual Cage, Timers"]
        EX["mesh_extract.py<br/>foreach_get + NumPy,<br/>Match by Name, Masks"]
        NAT["native.py<br/>ctypes ABI bridge"]
        UI --> EX --> NAT
    end

    subgraph Core["core/ (C++20 + Vulkan 1.2+ Headless)"]
        CAPI["turbobake_c.h / .cpp<br/>ABI C stable (TB_API)"]
        JOB["bake_job.cpp<br/>Worker thread asynchrone"]
        BVH["bvh.cpp + tangents.cpp<br/>Binned SAH 2D/3D + MikkTSpace<br/>+ Cage Normals"]
        SCENE["bake_scene.cpp<br/>GpuBakeScene persistante (VMA)"]
        IO["image_io.cpp<br/>PNG 16-bit / PNG 8-bit TPDF / EXR 32-bit"]
        CAPI --> JOB --> SCENE
        CAPI --> SCENE
        SCENE --> BVH
        JOB --> IO
    end

    subgraph Shaders["shaders/ (GLSL 460 -> SPIR-V)"]
        BM["bake_maps.comp<br/>AO, Normal, Curvature, ID,<br/>Height, Channel Pack + MSAA"]
        JFA["jfa_init / jfa_step / jfa_resolve<br/>Padding UV Jump Flooding"]
    end

    NAT -- "Pointeurs bruts float32/uint32" --> CAPI
    SCENE -- "Vulkan Compute Queue (volk)" --> BM --> JFA
```

### Arborescence complète

```text
blender-add-on-backer/
├── .github/workflows/
│   ├── ci.yml                       # CI multi-OS (Ubuntu + Lavapipe, Windows + MSVC/Vulkan SDK)
│   └── release.yml                  # Build Release x64 + packaging .zip + GitHub Release sur tag v*
├── core/
│   ├── CMakeLists.txt               # Cible SHARED `turbobake` (visibilité hidden, warnings stricts)
│   ├── include/
│   │   └── turbobake_c.h            # API C stable (handles opaques, structs POD, codes d'erreur)
│   └── src/
│       ├── turbobake_c.cpp          # Points d'entrée extern "C" + barrière try/catch
│       ├── vk_deps.cpp              # TU unique VOLK_IMPLEMENTATION + VMA_IMPLEMENTATION
│       ├── vk_context.hpp/.cpp      # Instance Vulkan 1.2+ headless, VolkDeviceTable, VMA, Validation
│       ├── vk_compute_test.hpp/.cpp # Compute test de diagnostic (Jalon 0)
│       ├── tangents.hpp/.cpp        # Tangentes MikkTSpace par coin + normales de cage étanches
│       ├── bvh.hpp/.cpp             # Binned SAH BVH 2D (UV) & 3D (monde) + palette Material ID
│       ├── bake_scene.hpp/.cpp      # Scène GPU persistante (VRAM) + pipeline tuilé + JFA + UBO
│       ├── bake_job.hpp/.cpp        # Thread worker asynchrone, progression 0..1 et annulation
│       └── image_io.hpp/.cpp        # Export PNG 16-bit, PNG 8-bit dithering TPDF, OpenEXR 32-bit
├── shaders/
│   ├── CMakeLists.txt               # Compilation GLSL -> SPIR-V via glslc (--target-env=vulkan1.2)
│   ├── test_gradient.comp           # Shader diagnostic dégradé/damier RGBA float32
│   ├── bake_maps.comp               # Uber-shader compute (AO, Normal, Curvature, ID, Height, ORM)
│   ├── jfa_init.comp                # Initialisation seeds JFA depuis ValidMask
│   ├── jfa_step.comp                # Passe ping-pong Jump Flooding (voisinage 3x3)
│   └── jfa_resolve.comp             # Résolution dilation UV (préserve les 4 canaux RGBA)
├── blender_addon/
│   ├── blender_manifest.toml        # Manifeste officiel Blender Extension 4.2+
│   ├── __init__.py                  # register() / unregister() + shutdown propre Vulkan
│   ├── native.py                    # Chargement .so/.dll + wrappers ctypes (Engine, Scene, Job)
│   ├── mesh_extract.py              # foreach_get + NumPy, Match by Name, cage, masques Paint
│   └── ui.py                        # Panneau N, Live Preview, Cage Wireframe, Timers non-bloquants
├── tests/
│   ├── CMakeLists.txt               # Cible Catch2 v3 + CTest
│   ├── test_vulkan_compute.cpp      # Tests C API + compute shader headless (Jalon 0)
│   ├── test_ao_bake.cpp             # Tests AO, JFA padding, PNG 16-bit, occlusion, cancel (Jalon 1)
│   ├── test_maps_bake.cpp           # Tests Normal MikkTSpace GL/DX, EXR, Curvature, ID, Groups (Jalon 2)
│   └── test_pro_v2.cpp              # Tests BakeScene preview, ORM Packing, Paint Offset/Skew (Jalon 3)
├── scripts/
│   └── package_addon.py             # Assemble l'archive .zip Blender Extension multiplateforme
├── CMakeLists.txt                   # Racine CMake >= 3.24 (C++20, vcpkg, glslc)
├── CMakePresets.json                # Presets Ninja : linux/windows Debug/Release (x64-windows-static-md)
├── vcpkg.json                       # Manifeste vcpkg épinglé (baseline 44819aa2a6c10e56...)
├── .clang-format
├── .gitignore
└── PROJECT_SUMMARY.md               # Ce document
```

---

## 2. Fonctionnalités livrées par jalon

### Jalon 0 — Bootstrap, Pont Blender & CI/CD
- **Gestion des dépendances via `vcpkg` en mode manifeste** (`vcpkg.json` avec baseline épinglée) : `vulkan-headers`, `volk`, `vulkan-memory-allocator`, `glm`, `lodepng`, `mikktspace`, `tinyexr` (+ `catch2` dans la feature `tests`).
- **Vulkan Headless 1.2+** (`vk_context.cpp`) :
  - Chargement dynamique du loader Vulkan via `volk` (`volk::volk_headers`, zéro lien statique sur `libvulkan.so` / `vulkan-1.dll`).
  - Table de fonctions par contexte (`VolkDeviceTable`) permettant d'instancier plusieurs contextes GPU/CPU sans collision.
  - Sélection automatique du meilleur GPU (`Discrete > Integrated > Virtual > CPU`), avec option `prefer_cpu_device` pour les tests CI sous Lavapipe.
  - Activation gracieuse des **Vulkan Validation Layers** (`VK_LAYER_KHRONOS_validation` + `VK_EXT_debug_utils`) si présents, et support préparé pour `VK_KHR_portability_enumeration` / `VK_KHR_portability_subset` (futur macOS / MoltenVK).
  - Allocation mémoire GPU via **VMA** (`VMA_STATIC_VULKAN_FUNCTIONS=0`, `VMA_DYNAMIC_VULKAN_FUNCTIONS=1`).
- **Bibliothèque dynamique 100 % autonome** : toutes les dépendances tierces sont liées statiquement (`x64-linux` et `x64-windows-static-md`), `libturbobake.so` / `turbobake.dll` n'embarquent aucune dépendance externe hormis la libc/CRT.
- **CI/CD GitHub Actions** :
  - `ci.yml` : matrice `ubuntu-latest` (Debug & Release, tests Vulkan réels sur **Mesa Lavapipe**) + `windows-latest` (MSVC x64 + Vulkan SDK caché) + `-DTB_WARNINGS_AS_ERRORS=ON` + check syntaxique Python.
  - `release.yml` : compilation Release Linux x64 et Windows x64, assemblage d'un `.zip` Blender Extension multiplateforme via `scripts/package_addon.py`, upload artifact et publication automatique de GitHub Release sur tag `v*`.

### Jalon 1 — MVP Baking GPU (Ambient Occlusion)
- **Extraction mesh Blender haute vitesse** (`mesh_extract.py`) : évaluation des modificateurs via depsgraph (`to_mesh()`/`to_mesh_clear()`), lecture des sommets, `corner_normals`, UVs et `loop_triangles` via `foreach_get` + **NumPy** en espace monde (zéro boucle Python).
- **Double Binned SAH BVH (16 bins, profondeur max 56)** (`bvh.cpp`) :
  - **BVH 2D espace UV** sur le low-poly : permet un mapping exact texel/sub-texel vers la surface 3D à n'importe quelle résolution et **MSAA natif (1x, 4x RGSS, 8x R2, 16x R2)** directement dans le compute shader, **sans jamais allouer de G-buffer 8K/16K**. Les sous-échantillons hors îlot UV sont ignorés (zéro bavure noire aux coutures).
  - **BVH 3D espace monde** sur le high-poly (ou self-bake low-poly) : nœuds compacts de 32 octets (`GpuBvhNode`) et triangles précalculés `(v0, e1, e2)` pour Möller–Trumbore rapide.
- **Ambient Occlusion GPU** (`bake_maps.comp`) : rayons hémisphériques pondérés cosinus avec séquence quasi-aléatoire R2 + rotation Cranley-Patterson (hash PCG), traversal `any_hit` à sortie anticipée.
- **Dispatch par tuiles adaptatif** (`64x64`, `128x128` ou `256x256`) : évite les timeouts GPU Windows (**anti-TDR**), fournit une progression fluide `0.0 -> 1.0` et permet une annulation instantanée entre deux tuiles.
- **Padding / Dilation UV par Jump Flooding Algorithm (JFA)** : 3 shaders (`jfa_init.comp`, `jfa_step.comp`, `jfa_resolve.comp`) en $\mathcal{O}(\log R)$ passes GPU.
- **Export PNG 16-bit et PNG 8-bit avec dithering TPDF** (`image_io.cpp`, via `lodepng`) avec flip vertical automatique entre la convention Blender (`y = 0` en bas) et PNG (`y = 0` en haut).
- **Exécution asynchrone non-bloquante** : worker `std::thread` côté C++ + polling `bpy.app.timers` (20 Hz) côté Blender avec barre de progression, bouton **Cancel** et rechargement automatique dans `bpy.data.images`.

### Jalon 2 — V1 Commerciale
- **Normal Map Tangent-Space MikkTSpace** (`tangents.cpp`, `bake_maps.comp`) :
  - Calcul des tangentes par coin de triangle via l'implémentation officielle **`mikktspace.c`** (`genTangSpaceDefault`), garantissant une compatibilité 100 % avec **Blender, Unreal Engine, Unity et Godot** (y compris sur les UVs miroirs).
  - Toggle **OpenGL (`+Y`)** / **DirectX (`-Y`)**.
- **Cage Virtuelle étanche & Preview Viewport** :
  - Calcul côté C++ de normales de cage moyennées par position 3D (`compute_cage_normals`) : élimine les fissures sur les arêtes dures (ex. cubes/chanfreins) tout en conservant les `corner_normals` splittées pour l'espace tangent MikkTSpace.
  - Dans Blender : slider **Cage Extrusion** + toggle **Preview Virtual Cage** affichant en temps réel un maillage wireframe semi-transparent (`TurboBake_CagePreview`) dilaté dans le viewport 3D.
- **Curvature Map** : sondage multi-rayons (8 directions autour du plan tangent) calculant le différentiel de normale local `dot(N_neighbor - N_hit, dir_k)` avec tone-mapping `0.5 + 0.5 * tanh(c * strength)` (crêtes convexes > 0.5, surfaces plates = 0.5, cavités concaves < 0.5).
- **Material ID Map** : extraction automatique des couleurs matériaux Blender (Principled BSDF Base Color -> `diffuse_color` -> palette Golden-Ratio déterministe en fallback), packées sans buffer additionnel dans les composantes `.w` de `GpuSceneTriNormals`.
- **Match by Mesh Name (`_low` / `_high`)** :
  - Détection automatique des paires `<nom>_low` / `<nom>_high*` dans Blender avec résumé en direct dans le panneau.
  - Attribution d'un `face_group_id` par paire et filtrage strict sur GPU (`match_by_group`) pour les rayons de projection, éliminant tout artefact d'interpénétration entre pièces adjacentes tout en gardant les ombres de contact réalistes en AO.
- **Export OpenEXR 32-bit float** (`TB_FORMAT_EXR_32` via `tinyexr`).

### Jalon 3 — V2 Pro
- **Scène GPU persistante (`tb_bake_scene`) & Preview quasi temps réel** (`bake_scene.cpp`) :
  - Construit les BVH, tangentes MikkTSpace, normales de cage, pipelines Vulkan et buffers VRAM **une seule fois**.
  - `tb_scene_render_preview` réutilise la scène GPU cachée pour re-rendre une preview en quelques millisecondes (**~1.9 ms à 6.8 ms** en 256×256 sur RTX 4060).
  - Dans Blender : toggle **Live Preview** avec timer debouncé mettant à jour `TurboBake_Preview` dès qu'un slider (Cage, Curvature, Normal Space, AO, Channel Packing) est modifié.
- **Channel Packing RGBA natif (ORM / ACH / Unity / Custom)** & **Height Map** :
  - `TB_MAP_CHANNEL_PACK` permet d'assigner librement à chaque canal `R, G, B, A` : `0.0`, `1.0`, `Ambient Occlusion`, `Curvature`, `Height`, `Material ID R/G/B`, avec inversion individuelle par canal (`channel_invert_mask`).
  - Optimisation GPU : les rayons AO et Curvature ne sont tracés que si au moins un des 4 canaux les demande.
  - `jfa_resolve.comp` copie les 4 canaux `RGBA` du seed le plus proche afin de préserver intact le canal Alpha packé (ex. Height en Alpha pour Unity Mask Map).
  - Presets en un clic dans Blender : **ORM**, **ACH**, **Unity**.
- **Paint Skew & Paint Offset** :
  - **Paint Skew** (`skew_map` float32 échantillonnée bilinéairement en UV) : `0.0` (noir) = projection selon la normale de cage lissée `cage_n`, `1.0` (blanc) = projection orthogonale stricte selon `n_low` (supprime les déformations de projection sur les surfaces planes/boulons).
  - **Paint Offset** (`offset_map` float32 échantillonnée bilinéairement en UV) : `0.5` (gris neutre) = `1.0×` `cage_extrusion`, `1.0` = `2.0×`, `0.0` = `0.0×`.
  - Boutons `+` dans Blender pour créer instantanément `TurboBake_SkewMask` (noir) et `TurboBake_OffsetMask` (gris 0.5) prêts pour le mode Texture Paint.
- **Uniform Buffer (`std140`, 112 octets)** remplaçant les gros push constants (réduits à 16 octets pour les coordonnées de tuile), assurant une extensibilité propre sous la limite Vulkan de 128 octets.

---

## 3. Référence rapide de l'API C (`core/include/turbobake_c.h`)

| Catégorie | Fonctions |
| :--- | :--- |
| **Cycle de vie & Infos** | `tb_get_version`, `tb_result_to_string`, `tb_init_vulkan`, `tb_shutdown_vulkan`, `tb_get_device_info`, `tb_get_last_error` |
| **Diagnostic** | `tb_test_compute` |
| **Bake asynchrone (one-shot)** | `tb_bake_start`, `tb_bake_get_status`, `tb_bake_cancel`, `tb_bake_wait`, `tb_bake_get_pixels`, `tb_bake_destroy` |
| **Scène GPU persistante (V2 Pro)** | `tb_scene_create`, `tb_scene_destroy`, `tb_scene_render_preview`, `tb_scene_bake_start` |

**Types de maps (`tb_bake_map_type`)** : `TB_MAP_AMBIENT_OCCLUSION`, `TB_MAP_NORMAL_TANGENT`, `TB_MAP_CURVATURE`, `TB_MAP_MATERIAL_ID`, `TB_MAP_CHANNEL_PACK`, `TB_MAP_HEIGHT`.
**Formats de sortie (`tb_output_format`)** : `TB_FORMAT_PNG_16`, `TB_FORMAT_PNG_8_DITHERED`, `TB_FORMAT_EXR_32`.

---

## 4. Guide de compilation, tests et packaging

### Prérequis
- CMake >= 3.24, Ninja, compilateur C++20 (GCC 13+, Clang 16+, MSVC 2022+)
- Vulkan SDK (`glslc`) + driver Vulkan 1.2+ (ou `mesa-vulkan-drivers` / Lavapipe pour tests CPU)
- `vcpkg` avec variable d'environnement `VCPKG_ROOT` pointant vers le dépôt vcpkg

### Commandes locales (Linux)

```bash
# 1. Build Debug + tests (GPU matériel)
cmake --preset linux-debug -DTB_WARNINGS_AS_ERRORS=ON
cmake --build --preset linux-debug
ctest --preset linux-debug --output-on-failure

# 2. Tests sur driver logiciel Mesa Lavapipe (identique CI Ubuntu)
TB_TEST_PREFER_CPU=1 ctest --preset linux-debug --output-on-failure

# 3. Build Release + tests
cmake --preset linux-release -DTB_WARNINGS_AS_ERRORS=ON
cmake --build --preset linux-release
ctest --preset linux-release --output-on-failure

# 4. Packaging de l'extension Blender 4.2+ (.zip)
python3 scripts/package_addon.py \
  --linux-lib build/linux-release/core/libturbobake.so \
  --shader-dir build/linux-release/shaders \
  --output dist/turbobake-0.1.0-linux-x64.zip
```

### Commandes locales (Windows x64 — Developer PowerShell for VS)

```powershell
cmake --preset windows-release -DTB_WARNINGS_AS_ERRORS=ON
cmake --build --preset windows-release
ctest --preset windows-release --output-on-failure
```

---

## 5. Guide d'utilisation dans Blender 4.2+

1. **Installation** : *Edit > Preferences > Get Extensions > (menu flèche en haut à droite) > Install from Disk…* -> sélectionner `dist/turbobake-0.1.0-linux-x64.zip` (ou le `.zip` multiplateforme produit par `release.yml`).
2. **Panneau TurboBake** : dans la vue 3D, appuyer sur `N` -> onglet **TurboBake**.
3. **Sélection des meshes** :
   - **Mode manuel** : assigner **Low-Poly** (avec UV map active) et optionnellement **High-Poly** (laisser vide pour self-bake).
   - **Mode Match by Mesh Name** : cocher *Match by Mesh Name* (suffixes `_low` / `_high`) — le panneau liste immédiatement le nombre de paires détectées.
4. **Cage virtuelle & Masques Paint** :
   - Ajuster **Cage Extrusion** et activer **Preview Virtual Cage** pour vérifier visuellement dans le viewport que la cage englobe bien le high-poly.
   - Cliquer sur `+` à côté de **Skew Mask** / **Offset Mask** pour générer des images prêtes à peindre en mode *Texture Paint*.
5. **Preview quasi temps réel** : activer **Live Preview** et afficher l'image `TurboBake_Preview` dans l'Image Editor pour ajuster les paramètres en direct.
6. **Bake final** : choisir la map (Normal, AO, Curvature, Material ID, Channel Packing ORM, Height), la résolution (jusqu'à 4K), le MSAA (1x/4x/8x/16x), le padding UV, le format (PNG 16-bit, PNG 8-bit dithered, OpenEXR 32-bit) et cliquer sur **Bake Map (GPU)**.

---

## 6. Résultats des vérifications locales

Toutes les vérifications ont été exécutées et validées à 100 % sur Linux x64 (GCC 13.3, Vulkan 1.4.312 / Mesa 25.2.8) :

| Vérification | Résultat | Détails |
| :--- | :---: | :--- |
| **Build Debug (`-Werror`)** | ✅ | 0 warning C++/GLSL |
| **Build Release (`-Werror`)** | ✅ | 0 warning C++/GLSL |
| **Tests Catch2 — RTX 4060 + Validation Layers** | ✅ **15 / 15** | 0 erreur de validation Vulkan (Debug & Release) |
| **Tests Catch2 — Mesa Lavapipe (`TB_TEST_PREFER_CPU=1`)** | ✅ **15 / 15** | 1.48 s en Debug, 2.13 s en Release |
| **Dépendances dynamiques (`ldd libturbobake.so`)** | ✅ | Uniquement `libstdc++`, `libm`, `libgcc_s`, `libc` |
| **Syntaxe Python (`py_compile`)** | ✅ | Tous les fichiers `blender_addon/*.py` et `scripts/package_addon.py` |
| **Smoke test Python `ctypes` + NumPy (V2 Pro)** | ✅ | Preview `256x256` Normal en **6.79 ms**, Packed ACH en **1.91 ms** sur RTX 4060 |
| **Archive Blender Extension** | ✅ | `dist/turbobake-0.1.0-linux-x64.zip` (11 fichiers, 1.09 Mo décompressé) |
