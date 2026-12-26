# Lift Barrier timing screen

200/200 validated rollouts including vanilla. Each row uses only matched scenes.

|Condition|Method|Vanilla|Method success|Wins|Losses|Recovered / lost to delay|Gate fired|
|---|---|---:|---:|---:|---:|---:|---:|
|normal|fixed|7/10|4/10|1|4|—|10/10|
|normal|grasp|7/10|7/10|0|0|—|0/10|
|normal|lift|7/10|9/10|2|0|—|10/10|
|normal|both|7/10|9/10|2|0|—|10/10|
|late|fixed|0/10|1/10|1|0|1/7|10/10|
|late|grasp|0/10|1/10|1|0|1/7|7/10|
|late|lift|0/10|0/10|0|0|0/7|10/10|
|late|both|0/10|2/10|2|0|2/7|10/10|
|slow|fixed|0/10|0/10|0|0|0/7|10/10|
|slow|grasp|0/10|0/10|0|0|0/7|10/10|
|slow|lift|0/10|0/10|0|0|0/7|10/10|
|slow|both|0/10|0/10|0|0|0/7|10/10|
|reverse|fixed|4/10|3/10|0|1|0/5|10/10|
|reverse|grasp|4/10|5/10|1|0|1/5|6/10|
|reverse|lift|4/10|5/10|1|0|1/5|10/10|
|reverse|both|4/10|4/10|1|1|1/5|10/10|

## Recoveries and normal retention on the same scene

- fixed / late recovered and retained 1/7 [1006]. Normal losses [1002, 1003, 1005, 1009].

- fixed / slow recovered and retained 0/7 []. Normal losses [1002, 1003, 1005, 1009].

- fixed / reverse recovered and retained 0/5 []. Normal losses [1002, 1003, 1005, 1009].

- grasp / late recovered and retained 1/7 [1003]. Normal losses [].

- grasp / slow recovered and retained 0/7 []. Normal losses [].

- grasp / reverse recovered and retained 1/5 [1009]. Normal losses [].

- lift / late recovered and retained 0/7 []. Normal losses [].

- lift / slow recovered and retained 0/7 []. Normal losses [].

- lift / reverse recovered and retained 1/5 [1006]. Normal losses [].

- both / late recovered and retained 2/7 [1003, 1008]. Normal losses [].

- both / slow recovered and retained 0/7 []. Normal losses [].

- both / reverse recovered and retained 1/5 [1004]. Normal losses [].
