# EDA: Foursquare TSMC2014 TKY

## 1. Data integrity

### Overview

```
check-ins                                               573703
users                                                     2293
venues                                                   61858
category IDs                                               385
category names                                             247
first check-in (local)                     2012-04-04 03:17:18
last check-in (local)                      2013-02-16 11:35:29
duplicate (user, venue, timestamp) rows                    577
distinct user-venue pairs                               211955
user-venue density (%)                                  0.1494
repeat check-ins (%)                                     63.05
```

### Category join coverage

```
check-ins with a path (%)      99.999
category IDs without a path     1.000
check-ins without a path        5.000
```

### Category IDs without a path

```
                 categoryId category_name  check-ins
0  4e51a0c0bd41d3446defbb2e         Ferry          5
```

### Venues with several category IDs

The venue table keeps each venue's most frequent category ID.

```
venues with > 1 category ID    557.00
share of venues (%)              0.90
share of check-ins (%)           1.85
```

### Examples

```
                    venueId           category names
0  4b05879cf964a520649c22e3        Bar | Beer Garden
1  4b05879ef964a520cd9c22e3                      Bar
2  4b0587a1f964a520989d22e3          Building | Mall
3  4b0587b8f964a52031a122e3        Food & Drink Shop
4  4b0587b9f964a52045a122e3  Department Store | Mall
```

### Venue coordinate spread

The venue table uses the median coordinate.

```
venues with > 1 coordinate     3468.0
median spread of those (m)       24.4
p90 spread (m)                   79.8
max spread (m)                13559.6
venues with spread > 100 m      257.0
venues with spread > 1 km        22.0
```

### UTC offsets (minutes)

```
                check-ins  share (%)
timezoneOffset                      
 540               573676     99.995
-480                    8      0.001
-300                    5      0.001
-240                    3      0.001
 60                     3      0.001
 600                    2      0.000
-420                    2      0.000
 480                    2      0.000
-360                    1      0.000
 420                    1      0.000
```

## 2. Interaction sparsity

### Per-user activity

```
                count   mean    std    min    10%    50%    90%     99%     max
checkins       2293.0  250.2  221.6  100.0  109.0  173.0  475.8  1158.3  2991.0
distinct_pois  2293.0   92.4   55.5    3.0   42.0   80.0  155.0   281.0   904.0
```

### Users that visited X POIs

```
users with < 10 distinct POIs (dropped by paper filter)            3
users with > 100 distinct POIs (history cut at max_p_num=100)    718
users with > 200 distinct POIs (history cut at max_p_num=200)     94
```

### Venue popularity

```
venues with 1 check-in (%)            43.800
venues with 2 check-ins (%)           16.900
venues with 3-4 check-ins (%)         14.800
venues with 5-9 check-ins (%)         11.800
venues with >= 10 check-ins (%)       12.700
venues with 1 user (%)                58.500
venues with 2 users (%)               18.000
venues with 3-4 users (%)             12.000
venues with 5-9 users (%)              6.800
venues with >= 10 users (%)            4.600
check-ins at top 1% of venues (%)     43.500
check-ins at top 10% of venues (%)    74.800
Gini of check-ins per venue            0.794
```

## 3. Chronological split (paper protocol)

### Users and pairs per split

```
       users   pairs
split               
test    2290   31660
train   2290  148415
val     2290   31863
```

### Cold POIs among held-out POIs

```
       held-out user-POI pairs  distinct POIs  pairs with a cold POI (%)  distinct cold POIs
split                                                                                       
val                      31863          17311                       22.9                6830
test                     31660          17390                       23.8                6915
```

### Category headroom: is the test POI's category already in the user's history?

```
            distinct nodes  test POI category in user's train history (%)  random unvisited POI (%)  lift
path level                                                                                               
level 1                 10                                           97.5                      93.7  1.04
level 2                173                                           81.1                      63.4  1.28
level 3                320                                           69.2                      45.9  1.51
leaf                   384                                           66.6                      40.7  1.64
```

### Unseen categories in test

```
test pairs whose leaf category has no train POI (%)    0.02
distinct unseen leaf categories in test                4.00
```

## 4. Time

### TLDA time slots

```
slots (24 hours x weekday/weekend)       48.0
min check-ins per slot                  350.0
median check-ins per slot             10269.0
max check-ins per slot                44368.0
weekend share of check-ins (%)           31.3
```

## 5. Category paths

### Depth: taxonomy vs data

```
       categories in taxonomy  categories used  venues  check-ins  check-ins (%)
depth                                                                           
1                          11                7     175        643            0.1
2                         457              140   21835     155672           27.1
3                         474              166   25217     357404           62.3
4                         241               66   13998      58184           10.1
5                          82                5     631       1795            0.3
6                          14                0       0          0            0.0
```

### Category names vs IDs

```
category names                     247.0
category IDs                       385.0
names with > 1 ID                   30.0
check-ins under those names (%)     52.7
```

### Names with several IDs

```
                           ids  paths  checkins                                                                                                                                           path_examples
category_name                                                                                                                                                                                          
College Academic Building   19     19      5981  Community and Government > Education > College and University > College Academic Building | Community and Government > Education > College and Univ...
Bar                         16     16     14940                                                   Arts and Entertainment > Night Club | Arts and Entertainment > Strip Club | Dining and Drinking > Bar
Food & Drink Shop           11     11     14023                                      Dining and Drinking > Food Court | Retail > Food and Beverage Retail | Retail > Food and Beverage Retail > Butcher
Other Great Outdoors        11     11      3298                                                         Dining and Drinking > Vineyard | Landmarks and Outdoors > Farm | Landmarks and Outdoors > Field
Government Building          8      8      5116  Community and Government > Government Building | Community and Government > Government Building > Capitol Building | Community and Government > Gov...
Medical Center               8      8      3280                               Health and Medicine > Dentist | Health and Medicine > Emergency Service > Emergency Room | Health and Medicine > Hospital
Clothing Store               8      8      2920                                      Retail > Boutique | Retail > Fashion Retail > Children's Clothing Store | Retail > Fashion Retail > Clothing Store
Hotel                        8      8      1902                    Dining and Drinking > Bar > Hotel Bar | Landmarks and Outdoors > Roof Deck | Travel and Transportation > Lodging > Bed and Breakfast
Athletic & Sport             8      8       780                       Sports and Recreation | Sports and Recreation > Baseball > Baseball Field | Sports and Recreation > Basketball > Basketball Court
Office                       7      7      8789  Business and Professional Services > Office | Business and Professional Services > Office > Coworking Space | Business and Professional Services > ...
Gym / Fitness Center         7      7      3486           Sports and Recreation > Gym and Studio | Sports and Recreation > Gym and Studio > Climbing Gym | Sports and Recreation > Gym and Studio > Gym
Stadium                      7      7      1469          Arts and Entertainment > Stadium | Arts and Entertainment > Stadium > Baseball Stadium | Arts and Entertainment > Stadium > Basketball Stadium
Airport                      5      5      2902  Travel and Transportation > Transport Hub > Airport | Travel and Transportation > Transport Hub > Airport > Airport Gate | Travel and Transportatio...
Music Venue                  4      4      1909  Arts and Entertainment > Performing Arts Venue > Music Venue | Arts and Entertainment > Performing Arts Venue > Music Venue > Jazz and Blues Venue ...
Theater                      4      4       556  Arts and Entertainment > Performing Arts Venue > Indie Theater | Arts and Entertainment > Performing Arts Venue > Opera House | Arts and Entertainm...
```

### Frequency buckets (RQ3)

```
                    categories  venues  checkins  check-ins (%)
bucket                                                         
rare (< 10 venues)         102     431      2582            0.5
medium (10-99)             168    6656     43929            7.7
frequent (>= 100)          114   54769    527187           91.9
```

### Top leaf categories

```
                                                           full_category_path  venues  users  checkins  check-ins (%)
0                    Travel and Transportation > Transport Hub > Rail Station     876   2239    192346          33.53
1                   Travel and Transportation > Transport Hub > Metro Station     427   1849     41177           7.18
2     Dining and Drinking > Restaurant > Asian Restaurant > Noodle Restaurant    3600   1899     17296           3.01
3                                                  Retail > Convenience Store    3150   1387     16796           2.93
4   Dining and Drinking > Restaurant > Asian Restaurant > Japanese Restaurant    5524   1990     15745           2.74
5               Retail > Computers and Electronics Retail > Electronics Store     352   1694     10915           1.90
6                                                      Retail > Shopping Mall     467   1671     10910           1.90
7                           Retail > Food and Beverage Retail > Grocery Store    1346   1209     10907           1.90
8             Dining and Drinking > Cafe, Coffee, and Tea House > Coffee Shop    1129   1359      8910           1.55
9                    Dining and Drinking > Cafe, Coffee, and Tea House > Café    2159   1493      8656           1.51
10                                            Landmarks and Outdoors > Bridge     813    857      8140           1.42
11                                           Travel and Transportation > Road    1091    677      7570           1.32
12                                                         Retail > Bookstore     631   1287      7412           1.29
13                                Business and Professional Services > Office     945    992      7064           1.23
14                    Travel and Transportation > Transport Hub > Bus Station     982    816      7051           1.23
15                    Dining and Drinking > Restaurant > Fast Food Restaurant    1002   1481      6742           1.18
16                                       Travel and Transportation > Platform     287    905      6625           1.15
17                                            Arts and Entertainment > Arcade     269    455      6090           1.06
18                                              Landmarks and Outdoors > Park     766   1073      5831           1.02
19                                         Landmarks and Outdoors > Structure     577   1120      4999           0.87
```

### Top root categories

```
                                    categories  venues  checkins  venues (%)  check-ins (%)
level1_category_name                                                                       
Travel and Transportation                   33    5254    268633         8.5           46.8
Dining and Drinking                        102   28913    105418        46.7           18.4
Retail                                      60   12639     92736        20.4           16.2
Landmarks and Outdoors                      29    3830     31897         6.2            5.6
Community and Government                    64    3932     26856         6.4            4.7
Arts and Entertainment                      41    2341     22603         3.8            3.9
Business and Professional Services          27    3171     17205         5.1            3.0
Sports and Recreation                       19     588      4766         1.0            0.8
Health and Medicine                          7    1006      3034         1.6            0.5
Nightlife Spot                               2     182       550         0.3            0.1
```

## 6. Category embeddings

### Coverage

```
categories used by venues     385
of those with an embedding    384
embedding dimension           384
```

### Per root category (level 1)

```
                                    categories  mean cos within  mean cos to others    gap
level-1 category                                                                          
Business and Professional Services          27            0.388               0.302  0.086
Arts and Entertainment                      41            0.472               0.313  0.159
Travel and Transportation                   33            0.454               0.284  0.170
Sports and Recreation                       19            0.444               0.271  0.173
Community and Government                    64            0.453               0.274  0.179
Landmarks and Outdoors                      29            0.512               0.281  0.231
Dining and Drinking                        102            0.564               0.297  0.267
Retail                                      60            0.612               0.298  0.314
Health and Medicine                          7            0.606               0.283  0.323
Nightlife Spot                               2            0.845               0.271  0.574
```

### Nearest neighbours

```
                                                               query  rank                                                                    neighbour  cosine
0                               Dining and Drinking > Bar > Sake Bar     1                                                    Dining and Drinking > Bar   0.826
1                               Dining and Drinking > Bar > Sake Bar     2                                         Dining and Drinking > Bar > Wine Bar   0.811
2                               Dining and Drinking > Bar > Sake Bar     3                                        Dining and Drinking > Bar > Hotel Bar   0.800
3                               Dining and Drinking > Bar > Sake Bar     4                                       Dining and Drinking > Bar > Whisky Bar   0.797
4                               Dining and Drinking > Bar > Sake Bar     5                                     Dining and Drinking > Bar > Cocktail Bar   0.790
5   Community and Government > Residential Building > Home (private)     1         Community and Government > Residential Building > Apartment or Condo   0.700
6   Community and Government > Residential Building > Home (private)     2                               Community and Government > Housing Development   0.587
7   Community and Government > Residential Building > Home (private)     3            Landmarks and Outdoors > States and Municipalities > Neighborhood   0.557
8   Community and Government > Residential Building > Home (private)     4                            Business and Professional Services > Funeral Home   0.543
9   Community and Government > Residential Building > Home (private)     5                   Community and Government > Government Building > City Hall   0.536
10                      Sports and Recreation > Gym and Studio > Gym     1                        Sports and Recreation > Gym and Studio > Climbing Gym   0.871
11                      Sports and Recreation > Gym and Studio > Gym     2                                       Sports and Recreation > Gym and Studio   0.855
12                      Sports and Recreation > Gym and Studio > Gym     3                            Sports and Recreation > Gym and Studio > Gym Pool   0.813
13                      Sports and Recreation > Gym and Studio > Gym     4  Community and Government > Education > College and University > College Gym   0.781
14                      Sports and Recreation > Gym and Studio > Gym     5                         Sports and Recreation > Gym and Studio > Yoga Studio   0.720
15   Dining and Drinking > Cafe, Coffee, and Tea House > Coffee Shop     1                     Dining and Drinking > Cafe, Coffee, and Tea House > Café   0.835
16   Dining and Drinking > Cafe, Coffee, and Tea House > Coffee Shop     2                 Dining and Drinking > Cafe, Coffee, and Tea House > Tea Room   0.694
17   Dining and Drinking > Cafe, Coffee, and Tea House > Coffee Shop     3                            Retail > Food and Beverage Retail > Grocery Store   0.678
18   Dining and Drinking > Cafe, Coffee, and Tea House > Coffee Shop     4                            Dining and Drinking > Dessert Shop > Cupcake Shop   0.657
19   Dining and Drinking > Cafe, Coffee, and Tea House > Coffee Shop     5                                       Arts and Entertainment > Internet Cafe   0.651
20                                   Landmarks and Outdoors > Bridge     1                                               Landmarks and Outdoors > River   0.659
21                                   Landmarks and Outdoors > Bridge     2                                             Travel and Transportation > Road   0.584
22                                   Landmarks and Outdoors > Bridge     3                                                       Landmarks and Outdoors   0.573
23                                   Landmarks and Outdoors > Bridge     4                                              Landmarks and Outdoors > Castle   0.568
24                                   Landmarks and Outdoors > Bridge     5                                                Landmarks and Outdoors > Park   0.566
```

### Near-duplicate embeddings (cosine >= 0.95)

```
                         category A                                     category B  cosine
0  Dining and Drinking > Restaurant  Dining and Drinking > Restaurant > Restaurant   0.966
```

### Embedding similarity vs behaviour

```
categories compared                                276.000
category pairs                                   37950.000
rho(embedding cosine, behaviour)                     0.180
rho(same level-1, behaviour)                         0.125
rho(embedding, behaviour) within same level-1        0.304
rho(embedding, behaviour) across level-1             0.124
```
