# The Cutter Effect
Cooper Katskee

## Introduction

As a Division I pitcher, I am constantly looking for new ways to improve
my game. One thing that caught my attention was adding a cutter (FC) to
my arsenal. Last spring at Nebraska, I only threw a four-seam fastball
(FB) as my fastball, and it wasn’t very effective. I ended up leading
the conference in home runs allowed, so when I got to Notre Dame, I knew
something had to change. The coaches brought up the idea of adding
another version of my FB to give hitters a different look. By the end of
the fall, the FC had become one of my better pitches. This made me
curious if pitchers at the professional level had seen similar results
or if I had just gotten lucky.

**Does adding an cutter to a pitcher’s arsenal make their fastball more
effective?** The main question I wanted to answer was whether adding an
cutter makes a pitcher’s fastball more effective. I wanted to look at
this at the MLB level and then circle back to my own numbers.

For this project, I am mainly looking at whiff percentage, which is just
how often a hitter swings and misses out of all the swings they take.

## The Data

I am using the MLB pitcher arsenal dataset from Kaggle, which is just a
sub-set of data from Baseball Savant which used Trackman to acquire the
data. I chose the wide version because each row represents a pitcher in
a given season. In the dataset, `ff` refers to the four seam fastball
and `fc` refers to the cutter.

``` python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

mlb = pd.read_csv("/Users/cooperkatskee/Desktop/Data Wrangling Final Data/pitcher_arsenal_wide.csv")
print(mlb.shape)
```

    (5716, 129)

## Cleaning the Data

There are a lot of columns I don’t need, so I started by selecting the
ones I was interested in and checking for duplicates and missing values.

``` python
columns = ["pitcher_id", "player_name", "season", "ff_pitches",
           "ff_whiff_pct", "ff_avg_speed", "ff_break_z_induced",
           "fc_pitches", "fc_usage_pct", "fc_whiff_pct",
           "fc_avg_speed", "fc_break_z_induced"]

mlb = mlb[columns].copy()
print(mlb[["pitcher_id", "season"]].duplicated().sum())
print(mlb.isna().sum())
mlb.head()
```

    0
    pitcher_id               0
    player_name              0
    season                   0
    ff_pitches             544
    ff_whiff_pct           558
    ff_avg_speed           418
    ff_break_z_induced     418
    fc_pitches            3711
    fc_usage_pct          3581
    fc_whiff_pct          3720
    fc_avg_speed          3583
    fc_break_z_induced    3583
    dtype: int64

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | pitcher_id | player_name | season | ff_pitches | ff_whiff_pct | ff_avg_speed | ff_break_z_induced | fc_pitches | fc_usage_pct | fc_whiff_pct | fc_avg_speed | fc_break_z_induced |
|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 405395 | Pujols, Albert | 2022 | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN |
| 1 | 424144 | Pérez, Oliver | 2020 | 39.0 | 18.2 | 89.5 | 15.5 | NaN | NaN | NaN | NaN | NaN |
| 2 | 424144 | Pérez, Oliver | 2021 | 12.0 | 0.0 | 88.9 | 15.5 | NaN | NaN | NaN | NaN | NaN |
| 3 | 424144 | Pérez, Oliver | 2022 | NaN | NaN | 88.8 | 18.8 | NaN | NaN | NaN | NaN | NaN |
| 4 | 425794 | Wainwright, Adam | 2020 | 86.0 | 12.5 | 89.2 | 14.7 | 213.0 | 22.9 | 22.4 | 85.0 | 6.1 |

</div>

There were no duplicates. I decided to look at the 2020–2025 seasons and
only include pitchers who threw at least 100 fastballs. I kept the
missing cutter values because they help me identify pitchers who didn’t
have a recorded cutter. It’s also worth noting that 2020 was a shortened
season due to Covid, but it should have no real impact on the results.

``` python
mlb = mlb[mlb["season"].isin([2020, 2021, 2022, 2023, 2024, 2025])]
mlb = mlb[mlb["ff_pitches"] >= 100]
mlb = mlb.dropna(subset=["ff_whiff_pct"])
mlb[["ff_pitches", "ff_whiff_pct", "fc_pitches"]].describe()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|       | ff_pitches  | ff_whiff_pct | fc_pitches  |
|-------|-------------|--------------|-------------|
| count | 2817.000000 | 2817.000000  | 989.000000  |
| mean  | 424.544196  | 21.690806    | 208.684530  |
| std   | 319.922999  | 6.528398     | 197.305564  |
| min   | 100.000000  | 2.900000     | 1.000000    |
| 25%   | 186.000000  | 17.200000    | 55.000000   |
| 50%   | 323.000000  | 21.400000    | 153.000000  |
| 75%   | 554.000000  | 25.900000    | 300.000000  |
| max   | 1861.000000 | 51.100000    | 1213.000000 |

</div>

## What Happens to the Fastball After Adding a Cutter?

I wanted to compare each pitcher’s fastball from one year to the next. I
used ‘pd.merge()’ to match the pitchers across consecutive seasons and
then calculated the change in their fastball whiff percentage.

``` python
previous = mlb[["pitcher_id", "season", "ff_whiff_pct",
                "fc_pitches", "fc_usage_pct"]].copy()
previous["season"] = previous["season"] + 1
previous = previous.rename(columns={"ff_whiff_pct": "FB_before",
                                    "fc_pitches": "FC_before",
                                    "fc_usage_pct": "FC_usage_before"})

pairs = pd.merge(mlb, previous, on=["pitcher_id", "season"], how="inner")
pairs["FB_change"] = pairs["ff_whiff_pct"] - pairs["FB_before"]
```

Now I can split the pitchers into two main groups, those who added a
cutter and those who didn’t have a recorded cutter in either season. To
count as adding a cutter, a pitcher had to throw at least 50 and use it
at least 5% of the time.

``` python
no_previous = pairs[pairs["FC_before"].isna() & pairs["FC_usage_before"].isna()]

added = no_previous[(no_previous["fc_pitches"] >= 50) &
                    (no_previous["fc_usage_pct"] >= 5)].copy()
no_fc = no_previous[no_previous["fc_pitches"].isna() &
                    no_previous["fc_usage_pct"].isna()].copy()

added["Group"] = "Added FC"
no_fc["Group"] = "No recorded FC"
comparison = pd.concat([added, no_fc], axis=0)
comparison["Group"].value_counts()
```

    Group
    No recorded FC    866
    Added FC           38
    Name: count, dtype: int64

Now that I have my two groups, I can use ‘groupby()’ and ‘mean()’ to
compare their averages. Each season comparison is weighted equally.

``` python
summary = comparison.groupby("Group")[["FB_before", "ff_whiff_pct", "FB_change"]].mean()
summary = summary.rename(columns={"FB_before": "Before",
                                  "ff_whiff_pct": "After",
                                  "FB_change": "Change"})
summary.round(2)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                | Before | After | Change |
|----------------|--------|-------|--------|
| Group          |        |       |        |
| Added FC       | 21.32  | 21.88 | 0.56   |
| No recorded FC | 22.76  | 21.90 | -0.86  |

</div>

I used `melt()` to put the before and after numbers into one column so I
could show both on the same graph.

``` python
plot_data = summary[["Before", "After"]].reset_index()
plot_data = plot_data.melt(id_vars=["Group"], var_name="Season", value_name="Whiff %")

plt.figure(figsize=(8, 5))
sns.barplot(data=plot_data, x="Group", y="Whiff %", hue="Season")
plt.title("Fastball Whiff Percentage Before and After")
plt.show()
```

![](Data_Wrangling_Final_files/figure-commonmark/cell-8-output-1.png)

As we can see, the 38 comparisons where an cutter was added saw an
increase in Fastball whiff percentage from 21.32% to 21.88%. The other
866 saw a decrease from 22.76% to 21.90%.

``` python
sns.barplot(data=comparison, x="Group", y="FB_change")
plt.title("Changes in Fastball Whiff Percentage")
plt.ylabel("Change (percentage points)")
plt.show()
```

![](Data_Wrangling_Final_files/figure-commonmark/cell-9-output-1.png)

The difference between the two groups was 1.42 percentage points.
Although it’s not a huge difference, it’s interesting to see that the
group that added an cutter saw more improvement. Obviously, there are
other factors that could have played a role. \## How Does the Cutter
Play Off the Fastball?

As pitchers, we talk a lot about how our pitches play off each other. I
wanted to see how different the fastball and cutter were in terms of
velocity and induced vertical break (IVB). To do this, I simply
subtracted the cutter numbers from the fastball numbers.

``` python
added["Velo separation"] = added["ff_avg_speed"] - added["fc_avg_speed"]
added["IVB separation"] = added["ff_break_z_induced"] - added["fc_break_z_induced"]

added[["Velo separation", "IVB separation", "fc_whiff_pct"]].mean().round(2)
```

    Velo separation     5.23
    IVB separation      8.79
    fc_whiff_pct       24.86
    dtype: float64

On average, there was a 5.23 mph difference in velocity and an 8.79-inch
difference in IVB. The cutter also had an average whiff percentage of
24.86%. I was curious if having more velocity separation was associated
with more swings and misses.

``` python
plt.figure(figsize=(8, 5))
sns.regplot(data=added, x="Velo separation", y="fc_whiff_pct")
plt.title("Fastball and Cutter Velocity Separation vs. Cutter Whiff Percentage")
plt.xlabel("Velocity separation (mph)")
plt.ylabel("Cutter whiff percentage (%)")
plt.show()

print(added["Velo separation"].corr(added["fc_whiff_pct"]).round(2))
```

![](Data_Wrangling_Final_files/figure-commonmark/cell-11-output-1.png)

    0.48

The correlation was 0.48, which shows that pitchers with more velocity
separation generally got more swings and misses on their cutter. This is
something I was interested in looking at with my own pitches. \##
Circling Back to My Own Arsenal

Now that I’ve looked at the MLB data, I wanted to see how my own numbers
compared from Nebraska this past spring to Notre Dame this fall.

Like I previously mentioned, I didn’t throw a cutter at Nebraska. So, I
left out the 16 pitches that were incorrectly tagged as one, most likley
being hard sliders. My fall data was already cleaned, so I used a simple
loop to pull my numbers (Player A) from all eight games and combined
them using ‘pd.concat()’.

``` python
spring_raw = pd.read_csv("/Users/cooperkatskee/Desktop/Data Wrangling Final Data/Cooper_Katskee_Nebraska_Spring_2026.csv")

print(spring_raw["PitchUID"].duplicated().sum())
spring_raw = spring_raw.drop_duplicates(subset="PitchUID")
print(spring_raw["TaggedPitchType"].value_counts())

games = ["Game_01.csv", "Game_02.csv", "Game_03.csv", "Game_04.csv",
         "Game_05.csv", "Game_06.csv", "Game_07.csv", "Game_08.csv"]

fall_games = []

for file in games:
    game = pd.read_csv("/Users/cooperkatskee/Desktop/Data Wrangling Final Data/" + file)
    game = game[game["Pitcher"] == "Player A"].copy()
    game["Game"] = file
    fall_games.append(game)

fall_raw = pd.concat(fall_games, axis=0)
fall_raw["TaggedPitchType"].value_counts()
```

    0
    TaggedPitchType
    Fastball     441
    Curveball    233
    Slider       231
    ChangeUp      83
    Cutter        16
    Sinker         4
    Name: count, dtype: int64

    TaggedPitchType
    Fastball     144
    Curveball     78
    Cutter        52
    ChangeUp      29
    Slider        24
    Name: count, dtype: int64

I selected the same columns from both datasets and split my pitches into
three maingroups: Spring FB, Fall FB and Fall FC. This makes it easier
to compare everything using the same code.

``` python
columns = ["TaggedPitchType", "RelSpeed", "InducedVertBreak",
           "HorzBreak", "SpinRate", "PitchCall"]

spring = spring_raw.loc[spring_raw["TaggedPitchType"] == "Fastball", columns].copy()
fall = fall_raw.loc[fall_raw["TaggedPitchType"].isin(["Fastball", "Cutter"]), columns].copy()

spring["Pitch"] = "Spring FB"
fall["Pitch"] = "Fall FB"
fall.loc[fall["TaggedPitchType"] == "Cutter", "Pitch"] = "Fall FC"

personal = pd.concat([spring, fall], axis=0)
print(personal.isna().sum())
personal["Pitch"].value_counts()
```

    TaggedPitchType     0
    RelSpeed            0
    InducedVertBreak    0
    HorzBreak           0
    SpinRate            0
    PitchCall           0
    Pitch               0
    dtype: int64

    Pitch
    Spring FB    441
    Fall FB      144
    Fall FC       52
    Name: count, dtype: int64

The same as above, I calculated whiff percentage by dividing swings and
misses by total swings. I also wanted to look at strike percentage,
velocity, movement and spin rate to see what else had changed.

``` python
swing_calls = ["StrikeSwinging", "FoulBall", "FoulBallNotFieldable",
               "FoulBallFieldable", "InPlay"]
strike_calls = swing_calls + ["StrikeCalled"]

personal["Swings"] = personal["PitchCall"].isin(swing_calls)
personal["Whiffs"] = personal["PitchCall"] == "StrikeSwinging"
personal["Strikes"] = personal["PitchCall"].isin(strike_calls)

results = personal.groupby("Pitch")[["RelSpeed", "InducedVertBreak", "HorzBreak", "SpinRate"]].mean()
results = results.rename(columns={"RelSpeed": "Velo", "InducedVertBreak": "IVB",
                                  "HorzBreak": "HB", "SpinRate": "Spin"})
results["Pitches"] = personal.groupby("Pitch").size()
results["Swings"] = personal.groupby("Pitch")["Swings"].sum()
results["Whiffs"] = personal.groupby("Pitch")["Whiffs"].sum()
results["Strike %"] = personal.groupby("Pitch")["Strikes"].mean() * 100
results["Whiff %"] = results["Whiffs"] / results["Swings"] * 100
results = results.loc[["Spring FB", "Fall FB", "Fall FC"]]
results.round(2)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|           | Velo  | IVB   | HB    | Spin    | Pitches | Swings | Whiffs | Strike % | Whiff % |
|-----------|-------|-------|-------|---------|---------|--------|--------|----------|---------|
| Pitch     |       |       |       |         |         |        |        |          |         |
| Spring FB | 90.48 | 18.14 | 12.13 | 2253.06 | 441     | 195    | 22     | 66.21    | 11.28   |
| Fall FB   | 90.45 | 19.58 | 13.48 | 2299.66 | 144     | 63     | 9      | 59.72    | 14.29   |
| Fall FC   | 84.21 | 3.49  | -0.38 | 2380.27 | 52      | 28     | 14     | 63.46    | 50.00   |

</div>

My fastball velocity stayed pretty much the same, but my IVB increased
from 18.14 to 19.58 inches. My whiff percentage also increased from
11.28% to 14.29%, although my strike percentage went down from 66.21% to
59.72%.

``` python
plt.figure(figsize=(8, 5))
sns.scatterplot(data=personal, x="HorzBreak", y="InducedVertBreak", hue="Pitch")
plt.title("My Spring and Fall Pitch Shapes")
plt.xlabel("Horizontal break (inches)")
plt.ylabel("Induced vertical break (inches)")
plt.show()
```

![](Data_Wrangling_Final_files/figure-commonmark/cell-15-output-1.png)

My fall fastball and cutter had 6.24 mph of velocity separation and
16.09 inches of IVB separation. The cutter now gives hitters a different
look, and looks to open up my aresenal even more.

``` python
plt.figure(figsize=(8, 5))
sns.barplot(data=results.reset_index(), x="Pitch", y="Whiff %", color="steelblue")
plt.title("My Spring and Fall Whiff Percentages")
plt.show()
```

![](Data_Wrangling_Final_files/figure-commonmark/cell-16-output-1.png)

My cutter generated 14 whiffs on 28 swings (50%). Though it’s a small
sample, it was encouraging to see. I also wanted to check how my
fastball performed within the fall itself.

``` python
print(fall_raw[fall_raw["TaggedPitchType"] == "Cutter"].groupby("Game").size())
fall_fb = fall_raw[fall_raw["TaggedPitchType"] == "Fastball"].copy()
fall_fb["Period"] = "Games 3-8"
fall_fb.loc[fall_fb["Game"].isin(["Game_01.csv", "Game_02.csv"]), "Period"] = "Games 1-2"
fall_fb["Swings"] = fall_fb["PitchCall"].isin(swing_calls)
fall_fb["Whiffs"] = fall_fb["PitchCall"] == "StrikeSwinging"
fall_summary = fall_fb.groupby("Period")[["Swings", "Whiffs"]].sum()
fall_summary["Whiff %"] = fall_summary["Whiffs"] / fall_summary["Swings"] * 100
fall_summary.round(2)
```

    Game
    Game_03.csv     4
    Game_04.csv     3
    Game_05.csv    17
    Game_06.csv     6
    Game_07.csv    12
    Game_08.csv    10
    dtype: int64

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|           | Swings | Whiffs | Whiff % |
|-----------|--------|--------|---------|
| Period    |        |        |         |
| Games 1-2 | 13     | 4      | 30.77   |
| Games 3-8 | 50     | 5      | 10.00   |

</div>

It’s also worth noting I didn’t add the cutter to live batters until
after my first two fall games. My fastball whiff percentage in those
games was 30.77% (4 of 13 swings) compared to 10% (5 of 50) in games
three through eight. This is another reason I don’t want to attribute
all of my spring-to-fall changes to the cutter.

## Conclusion

GGoing into this project, I wanted to see if adding an cutter could make
a pitcher’s fastball more effective. Looking at the MLB data, pitchers
who added an cutter generally saw more improvement than those who
didn’t, but that doesn’t necessarily mean the cutter was the reason.

Looking at my own numbers, I’m really happy with how my cutter has
developed, but there is still plenty of room for improvement with my
fastball, especially when it comes to throwing strikes. My biggest
takeaway from this project is that it’s not just about how good each
individual pitch is, but how well they play off each other.

## Data Sources

- [MLB Pitcher Arsenal Dataset –
  Kaggle](https://www.kaggle.com/datasets/yasunorim/mlb-pitcher-arsenal-2020-2025)
- Nebraska Spring 2026 TrackMan Data
- Notre Dame Fall 2026 TrackMan Data
