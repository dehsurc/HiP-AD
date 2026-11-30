. Method
3.1. Overview
The overall network architecture of HiP-AD is illustrated
in Fig. 3. It consists of a backbone followed by a feature
pyramid network (FPN) module that extracts multi-scale fea-
tures {Fi}V
i=1 from multi-view images {Ii}V
i=1, and a unified
decoder with various task-specific heads. The unified de-
coder takes hybrid task anchors and queries as inputs, which
are concatenated from agent queries Qa ∈RNa ×C , map
queries Qm ∈RNm ×C , and planning queries Qp ∈RNp ×C
,
where N represents the number of queries and C denotes
the feature channel size. The agent query corresponds to
object detection and motion prediction, while the map and
multi-granularity planning queries (Sec. 3.3) manage online
mapping and trajectory prediction. The detection and motion
prediction heads, along with the map and planning heads,
predict their respective tasks. The planning head outputs tem-
poral, spatial, and driving-style waypoints for ego-vehicle
control. Additionally, the top ka,km,kp updated queries are
stored in memory for subsequent temporal interactions.
3.2. Unified Decoder
As shown in Fig. 3 and in detail in Fig. 4, the unified
decoder consists of three modules: the Temporal Interac-
tion Module, the Collaborative Interaction Module, and the
Task Deformable Aggregation Module. Each module is
designed to facilitate temporal, cross-task, and task-image
interactions, respectively. Each input task query is associ-
ated with a corresponding anchor. The agent query uses
box anchors, Aa ∈RNa ×Da , while the map query utilizes
polyline anchors, Am ∈RNm ×Dm , initialized through a
clustering algorithm, where D denotes the anchor dimen-
sion. We also model the planning query as a polyline anchor
Ap ∈RNp ×Dp using its T future waypoitns.
Temporal Interaction. The Temporal Interaction Module
establishes communication between the features of the cur-
rent task and those of historical tasks, which are retained
from the previous inference frame via a top kselection mech-
anism. As shown in the bottom left of the Fig. 4, there are
three distinct cross-attention mechanisms for each task’s
temporal interaction, as well as an additional cross-attention
updated task queries
Temporal
Interaction Module
Collaborative
Interaction Module
Task Deformable
Attention Module
agent map plan
FFN & Norm × L
C C
DA DA DA
proj. proj. proj.
DA Deformable Attention Module
reference point
sampling point
C C concatenation
sampling offset
Norm
Unified Self-Attn
C C
Self-Attn Self-Attn
Self-Attn
Front View
agent map plan
agent
map
plan
Collaborative Attention Map
temporal spatial driving-style
combine
C C
Cross-Attn Cross-Attn Cross-Attn
K
K
Q
Q K
K
Cross-Attn
Q
Q
agent map plan
temporal task queries
agent map plan
task queries
Multi-Granularity Planning Query
Figure 4. Illustration of the detailed architecture of three submod-
ules within the unified decoder layer for comprehensive interaction.
mechanism that enables enhanced interaction between the
planning query and temporal perception queries, focusing
on historical surrounding elements.
Collaborative Interaction. The Collaborative Interaction
Module enables cross-task interaction. It incorporates three
separate self-attention mechanisms, each dedicated to an
individual task, as well as a unified self-attention module
to apply interaction across tasks. Instead of using global
attention, we construct a geometric attention map for each
query pair to focus on local and relative elements. Using
perception query as an example, following [34], we dynami-
cally adjust BEV receptive fields through scaling distance as
attention weight.
Attention(Q,K,V) = Softmax( QKT
√C
−τD)V, (1)
where τ is a learnable coefficient computed from Qby MLP
functions. Drepresents the Euclidean distance between two
object instances, denoted as (di,j ). Similarly, we extend the
computation of minimum distances to generate the attention
weight by incorporating interactions between map-agent,
map-map, and agent-map anchors. For planning queries,
there are no distance constraints, allowing them to access
information from all tasks.
Task Deformable Attention. Unlike previous works [22],
which employ global attention to interact with all multi-view
image features, we leverage separate deformable attention
modules to sample local sparse features tailored to each task
query. Specifically, we project task anchors to multi-view im-
ages through the camera parameters, as used in [33, 49]. For
planning, we distribute reference waypoints across various
predefined height values and then project them onto multi-
view images. To sample features of neighboring points, we
employ several MLPs to learn spatial offsets and associated
weights based on the projected reference points. The process
of planning deformable attention (PDA) can be formulated
as:
PDA(Qp,F) =
DeformAttn(Qp,P(Ap),Fi), (2)
i∈V
where Pindicates a project function. Therefore, it integrates
features around the future trajectory to learn the sparse scene
representation, avoiding a potential collision.
3.3. Hierarchical and Multi-granularity Planning
Hierarchical Waypoints. Different from previous way-
points designs [23, 43], we not only utilize temporal and
spatial waypoints, but also introduce driving-style waypoints,
as shown in Fig. 2 (d). While similar to temporal waypoints,
driving-style waypoints further integrate the velocity to learn
ego action in complex environment. Additionally, a multi-
sampling strategy is applied to enable rich trajectory supervi-
sion and precise control. This strategy combines dense and
sparse intervals for spatial waypoints, high and low frequen-
cies for temporal and driving-style waypoints, and further
incorporates varying speeds for driving-style waypoints.
As a result, sparse-interval waypoints provide a broader
global context, which aids in advanced decision-making
while dense-interval waypoints enable fine-grained control
for precise maneuvering. The temporal and spatial way-
points, along with high-low frequency and dense-sparse in-
terval sampling strategies, complementarily contribute to
more robust and effective planning. Moreover, driving-style
waypoints with different speeds provide a rich understand-
ing of scenarios such as overtaking or emergency braking,
thereby providing flexible longitudinal control in close-loop
evaluation.
Multi-granularity Planning Query. We construct multi-
granularity planning queries to predict these heterogeneous
waypoints. As illustrated in Fig. 5, there are Ng granularity,
which consist of temporal, spatial, and driving-style plan-
ning queries with nt, ns, nd ×nt sampling strategies. Each
granularity planning query includes Nm modality, repre-
senting trajectories like left, straight, right, etc. The total
number of multi-granularity planning queries is given by
Np = Nm ×Ng , where Ng = nt + ns + nd ×nt.
Upon processing through the unified decoder, planning
queries of varying granularities within a single modality are
aligned and aggregated to create a fused query, enhancing
information complementarity and overall effectiveness. The
fused query is employed to predict waypoints across all
granularities, leveraging additional supervision to optimize
trajectory. The process is formulated as follows:
Qi
f use=
j∈Ng
Qij
p , (3)
temporal
Multi-Granularity Planning Query
spatial driving-style
Modalities
left
straight
right
expand
matched
sum
fused query
temporal
reg heads
reference group
(match with GT)
spatial
reg heads
-th query goup
driving-style
reg heads
Spatial
Reg_Heads
Driving-style
Reg_Heads
outputs
waypoints
Figure 5. The illustration of multi-granularity query architecture
with alignment fusion for waypoints prediction. We omit the classi-
fication head for clarity.
where i, jare the i-th modality and j-th granularity, respec-
tively. Qi
f use represents the fused query of i-th modality.
We use Ng MLPreg layers to regress different granularity of
temporal
Temporal
waypoints Wi,j , while all granularity share the same modal-
Reg_Heads
ity score layer MLPcls-m,
spatial
Wi,j = MLPj
reg (Qi
f use)
Si
= MLPi
m
cls-m(Qi
f use),
(4)
Output waypoints
where modality score Sm is used in the inference step to
select the best modality. Additionally, a driving-style classi-
fication head is used for final waypoints selection.
driving-style
Si
d = MLPi
cls-d(Qi
f use). (5)
Align Matching. In the training process, a winner-takes-all
matching approach is employed within each query group,
which includes all modalities with a specific granularity, to
select the optimal modality for optimization. Instead of per-
forming independent matches for each group of waypoints,
we introduce an align matching strategy that designates a
single group of waypoints as the reference waypoints Wi,ref
along with its corresponding GroundTruth GTref for match-
ing.
ref = arg min
(L2(Wi,ref
−GTref)), (6)
i
where ref represents the best matching index in reference
query group. All other groups then share the same matching
results to align with the matched planning modalities on rest
query groups. Consequently, the gradients across all granu-
larities of the optimally matched modality can be effectively
backpropagated.
Based on this mechanism, nd driving-style waypoints
are selected after the align-matching. Each driving-style
waypoints is responsible for an area of velocity. Different
from spatial or temporal waypoints that optimize across all
granularities, we only select one granularity of driving-style
waypoints to optimize, ensuring that each granularity of
waypoints learns corresponding actions to various complex
Method Open-loop Metric Closed-loop Metric
Avg. L2 ↓ Driving Score ↑ Success Rate(%) ↑ Efficiency ↑ Comfortness ↑
AD-MLP [57] UniAD-Tiny [16] UniAD-Base [16] VAD [23] SparseDrive [49] GenAD [59] DiFSD [48] DriveTransformer-Large [22] 3.64 0.80 0.73 0.91 0.87 0.70 0.62 18.05 0.00 48.45 22.63
40.73 13.18 123.92 47.04
45.81 16.36 129.21 43.58
42.35 15.00 157.94 46.01
44.54 16.71 170.21 48.63
- 44.81 15.90 - -
52.02 21.00 178.30 -
63.46 35.01 100.64 20.78
TCP-traj* [55] ThinkTwice* [20] DriveAdapter* [19] 1.70 0.95 1.01 59.90 30.00 76.54 18.08
62.44 31.23 69.33 16.22
64.22 33.08 70.22 16.01
HiP-AD 0.69 86.77 69.09 203.12 19.36
Table 1. Open-loop and Closed-loop results of planning in Bench2Drive. Avg. L2 is averaged over the predictions in 2 seconds under 2Hz. *
denotes expert feature distillation.
Method Ability (%) ↑
Merging Overtaking Emergency Brake Give Way Traffic Sign Mean
AD-MLP [57] UniAD-Tiny [16] UniAD-Base [16] VAD [23] DriveTransformer-Large [22] 0.00 0.00 0.00 0.00 4.35 8.89 9.33 20.00 20.00 15.43 14.10 17.78 21.67 10.00 14.21 8.11 24.44 18.64 20.00 19.15 17.57 35.00 48.36 40.00 52.10 0.87
14.73
15.55
18.07
38.60
TCP-traj* [55] ThinkTwice* [20] DriveAdapter* [19] 12.50 22.73 52.72 40.00 46.63 13.72 22.93 52.99 50.00 47.78 14.55 22.61 54.04 50.00 50.45 34.92
37.48
38.33
HiP-AD 50.00 84.44 83.33 40.00 72.10 65.98
Table 2. Multi-Ability Results of E2E-AD Methods in Bench2Drive.* denotes expert feature distillation.
driving scenarios. This process is informed by the ground
truth of the temporal waypoints.
3.4. Waypoints Selection and Action Control
Selection. During the inference step, the final waypoints are
computed through a two-step selection process. First, the
optimal modality is selected based on the predicted modality
score Sm. Second, specific granularity waypoints are chosen
according to predefined rules: dense intervals are selected
for spatial waypoints, and high-frequency waypoints are pre-
ferred for temporal granularity. For driving-style waypoints,
the selection is based on the highest score from the predicted
style classifications.
Control. Similar to CarLLaVA [43], we employ spatial way-
points for lateral control. For longitudinal control, we first
evaluate the speed of the computed driving-style waypoints
to ensure their alignment with the predefined velocity ranges
associated with the selected driving style. If the speeds are
consistent, the driving-style waypoints are used to control
the ego vehicle; otherwise, longitudinal control reverts to
temporal waypoints.
3.5. Loss Functions
HiP-AD can be end-to-end trained and optimized in a fully
differentiable manner. The overall optimization function
includes four primary tasks (detection, motion prediction,
mapping, and planning). Each primary task can be opti-
mized using both classification and regression losses with
corresponding weight. The overall loss function can be for-
mulated as follows:
Loverall = Ldet + Lmotion + Lmap + Lplan. (7)
The planning loss consists of multi-granularity waypoints
regression loss and classification loss with modality and
driving-style:
Lplan=
Ng
Lj
reg + Lm
cls + Ld
cls, (8)
Ng is the number of granularity. We do not use any constraint
losses [6, 23] nor de-noising tricks [48] in planning.
4. Experiments
4.1. Dataset and Metrics
Dataset. In order to comprehensively evaluate the perfor-
mance of the end-to-end autonomous driving algorithm, our
experiments are mainly conducted on challenging closed-
loop benchmark Bench2Drive [21] dataset, which collects
1000 short clips uniformly distributed under 44 interactive
scenarios in CARLA v2 [12]. There are 950 clips for train-
ing and 50 clips for open-loop validation. Furthermore, it
provides closed-loop evaluation protocols under 220 test
routes for fair comparison. We also evaluate the open-loop
Method L2 (m) ↓ Collision (%) ↓ Latency ↓ FPS ↑
1s 2s 3s Avg. 1s 2s 3s Avg.
VAD-Base [23] GenAD [59] SparseDrive-S [49] DiFSD-S [48] DriveTransformer-Large [22] 0.41 0.70 1.05 0.28 0.49 0.78 0.29 0.58 0.96 0.15 0.31 0.56 0.16 0.30 0.55 0.72 0.52 0.61 0.33 0.33 0.03 0.19 0.43 0.08 0.14 0.34 0.01 0.05 0.18 0.00 0.06 0.19 0.01 0.06 0.15 0.21 0.19 0.08 0.08 0.07 224.3 149.2 111.1 93.7 221.7 4.5
6.7
9.0
10.7
4.5
HiP-AD 0.28 0.53 0.87 0.56 0.01 0.05 0.15 0.07 109.9 9.1
Table 3. Open-loop planning evaluation results on the nuScenes validation dataset with the evaluation protocol [28]. Latency and FPS of
DriveTransformer [22] are measured on NVIDIA H800 GPU while the others are measured on NVIDIA 3090 GPU.
Method detection map track motion
mAP↑ NDS↑ mAP↑ AMOTA↑ minADE↓
UniAD [16] VAD [23] SparseDrive-S [49] DiFSD [48] 0.380 0.359 0.276 0.397 0.418 0.525 0.410 0.528 - - -
0.476 0.551 0.560 - -
0.386 0.62
- -
HiP-AD 0.424 0.535 0.571 0.406 0.61
Table 4. Comparison of perception, mapping, tracking, and motion
prediction performance on the nuScenes validation dataset.
Variants PDA MG Closed-loop
Driving Score↑ Success Rate(%)↑
Sequential ✓ ✓ 73.2 45.5
Unified
- - 41.3 16.4
✓- 49.7 25.5
- ✓ 76.4 47.2
✓ ✓ 88.3 72.7
Table 5. Ablation study of the architecture and proposed modules.
PDA: Planning Deformable Attention; MG: Multi-Granularity.
performance on the realistic dataset nuScenes [2], which
comprises 1,000 videos divided into training, validation, and
testing sets with 700, 150, and 150 videos, respectively.
Metrics. For closed-loop evaluation, we employ the official
evaluation metrics recommended in Bench2Drive: Driving
Score (DS), Success Rate (SR), Efficiency (Eff.), and Com-
fortness (Com.). For open-loop evaluation in both dataset,
we follow previous works [16, 23], using L2 Displacement
Error (L2) and Collision Rate (CR) to measue the planning
trajectory. The results of 3D object detection, tracking, and
online mapping on nuScenes dataset are also reported with
commonly used metrics [2, 27, 30].
4.2. Implementation Details
We adopt ResNet50 as the backbone with 6 decoder layers,
utilizing an input resolution of 640 ×352 in Bench2Drive,
which serves as the default dataset for our experiments. We
establish fixed quantities for hybrid task queries, consisting
of 900 agents, 100 maps, and 480 planning queries. Each
planning query includes 48 modalities, with 10 granularities
per modality. These granularities include spatial waypoints
sampled at uniform intervals of 2m and 5m, temporal way-
points sampled at frequencies of 2Hz and 5Hz, and manual
divisions of driving styles across three speed ranges: [0,0.4),
[0.4,3), and [3,10) m/s, each with two frequency settings.
Target points and high-level commands are embedded into
the planning head through MLPs, while the ego status is
excluded from inputs.
The training process consists of two phases. Initially,
we disable the driving-style head for 12 epochs, followed
by 6 epochs of fine-tuning with the driving-style head en-
abled. We train the model on 8 NVIDIA 4090 GPUs with
a total batch size of 32. The AdamW optimizer and Co-
sine Annealing scheduler are utilized with an initial learning
rate of 2 ×10−4 and a weight decay of 0.01. Training on
the nuScenes dataset using a similar process. Additional
implementation details are provided in the appendix

HiP-AD: Hierarchical and Multi-Granularity Planning with Deformable
Attention for Autonomous Driving in a Single Decoder
Supplementary Material
A. Comparison with Previous E2E-AD Methods
We summarize two key differences between HiP-AD and pre-
vious E2E-AD methods, primarily in planning query design
and planning interaction, as illustrated in Tab. 1. Compared
to previous E2E-AD models, we introduce driving-style way-
points prediction to enhance the precision of autonomous
vehicle steering and acceleration/deceleration. Furthermore,
we employ a multi-granularity strategy to provide comple-
mentary long-short information, enriching the addtional su-
pervision. Moreover, we develop a comprehensive inter-
action mechanism in which the planning query not only
interacts with perception tasks but also engages with sparse
image features through planning deformable attention, facil-
itating the learning of unannotated scene information.
B. More Implementation Details
Supervision. All ground truth (GT) of multi-granularity
waypoints are derived from the future trajectory of the ego
vehicle, differing primarily in the sampling method or strat-
egy. For example, we gather all future locations of the ego
car within a single video and apply linear fitting to obtain a
trajectory function. Then, we can sample from this function
at any equal distance intervals to attain the ground truth of
spatial waypoints. In contrast, temporal and driving-style
predictions share the same ground truth of temporal way-
points, which is sampled directly from future locations at
equal time intervals.
In addition to directly supervising perception and trajec-
tory, we also incorporate additional supervisory signals to
enhance the training process. The auxiliary supervision in-
cludes a sparse depth map and ego status, which can be
formulated as follows:
Laux = Ldepth + Lstatus. (1)
Ablation Routes. There are 220 routes in the Bench2Drive
closed-loop test routes, officially divided into 44 scenarios
based on various weather conditions and scene events. It
is computationally exhaustive for us to conduct all exper-
iments on the total number of test routes. Therefore, to
conserve computational resources, we utilize a small test set
on Bench2Drive for our closed-loop ablation experiments.
It consists of 55 routes (25% of 220) which can be divided
into two parts. The first part includes 44 routes, selected one-
to-one from each of the 44 scenarios, while the remaining
11 routes are chosen randomly. This small test set not only
includes all scenarios but also maintains the distribution of
the total test routes for comprehensive evaluation. We list
route IDs in Tab. 2.
Speed Setting. The speed of driving-styles is empirically
divided into three intervals: [0, 0.4), [0.4, 3), and [3, 10).
Each interval corresponds to different driving scenarios.
• The interval 0-0.4 corresponds to parking maneuvers.
• The interval 0.4-3 corresponds to low-speed actions, such
as strategic lane changes and stop-and-go situations.
• The interval 3-10 corresponds to normal driving.
NuScenes Training. The training parameters on nuScenes
dataset are similar to those used in Bench2Drive, except
that the resolution is changed to 704 ×256. Moreover, the
training process is different from Bench2Drive, consider-
ing the different intentions between open-loop and closed-
loop evaluations. First, since nuScenes does not require
precise control, we disenable driving-style waypoints dur-
ing training and use temporal waypoints for performance
evaluation. Second, as a multi-task learning framework, we
adopt the training approach used in SparseDrive [49] to max-
imize perception performance, which entails first training
the perception component, followed by motion prediction
and planning.
Closed-loop Inference. Although we employ waypoints
at varying frequencies for supervision, our model is trained
and inferenced at 2Hz. Considering that the operational fre-
quency during the Bench2Drive closed-loop simulation is
10Hz, we set up multiple memory modules (e.g., 5) to ensure
the inference frequency aligns with the training phase at 2Hz.
It means only one memory is available in each timestamp
to output temporal task queries and keep top kupdated task
queries. Following [49], we set kas 600 for agent queries,
0 for map queries, and 480 for planning queries. Addition-
ally, we list the inference time and parameters of the model
in Tab. 3.
C. More Experiments
Ganularity Selection. We output spatial waypoints at dense
and sparse distance intervals, along with high-frequency
and low-frequency temporal waypoints, as well as driving-
style waypoints. Therefore, we conduct an ablation study
to explore which configuration yields better vehicle control
in closed-loop system. As shown in the 4, there are four
combinations: dense and sparse intervals, as well as high and
low frequencies. Among these, the sparse-interval and low-
frequency combination perform the worst, while the dense-
interval and high-frequency combination provide the best
vehicle control. Therefore, we chose the dense-interval and
Planning waypoints Planning interaction
Method
heterogeneours waypoints multi-granularity perception scenes representations
default / temporal spatial driving-style BEV global images sparse images
UniAD [16] ✓ ✓
VAD [23] ✓ ✓
Para-Drive [54] ✓ ✓
GenAD [59] ✓ ✓
SparseDrive [49] ✓ ✓
DiFSD [48] ✓ ✓
DriveTransformer [22] ✓ ✓ ✓
CarLLaVA [43] ✓ ✓ ✓ ✓
HiP-AD (ours) ✓ ✓ ✓ ✓ ✓ ✓
Table 1. Comparison of representative related models and our HiP-AD in terms of planning query design and planning interaction.
Scenarios Route IDs
44 scenarios
1711, 1773, 1790, 1825, 1852, 1956, 2050, 2082, 2084, 2115, 2127,
2144, 2164, 2201, 2204, 2273, 2286, 2373, 2390, 2416, 2509, 2534,
2664, 2709, 2790, 3086, 3248, 3364, 3436, 3464, 3540, 3561, 3936,
14194, 14842, 17563, 17752, 23658, 23695, 23771, 23901, 26458, 28087, 28099
11 random routes 1792, 2086, 2129, 2283, 2539, 2668, 26406, 26956, 27494, 27532, 28154
Table 2. A small test set of Bench2Drive for ablation experiments.
Dataset Parameters GFLOPs Latency FPS
Setting Interaction Closed-loop Metric
Driving Score↑ Success Rate(%)↑
nuScenes Bench2Drive 90.0M 97.4M 202.9 256.9 109.9ms 138.9ms 9.1
7.2
Global Sparse Cross Attention Deformable Attention 73.4 49.1
84.2 65.5
Table 3. The model is measured on a single NVIDIA 3090 GPU.
Control Lon. Lat. Closed-loop Metric
Driving Score↑ Success Rate(%)↑
2Hz 5m 2Hz 2m 5Hz 5m 5Hz 2m 76.35 52.72
79.03 56.36
81.85 65.45
86.05 69.09
Table 4. Ablation study on controlling ego-vehicle under different
configurations.
Number Closed-loop Metric
DS ↑ SR(%) ↑ Eff. ↑ Com. ↑
18 48 86.56 62.27 197.21 17.35
86.77 69.09 203.12 19.36
Table 5. Comparison of the number of modalities: ‘Eff.’ and ‘Com.’
are abbreviations for Efficiency and Comfort.
high-frequency combination as the final control method for
our model. It is worth noting that even the worst combination
our approach still outperforms the previous state-of-the-art
methods. This clearly demonstrates the superiority of our
method.
Number of Modalities. Previous methods [49] usually use
18 modalities in Bench2Drive. We provide our 18 modalities
Table 6. Comparison of Global and Sparse Interactions.
results in Tab. 5. The Driving Score, Efficiency and Comfort-
ness are similar on modalities 18 and 48. The 48 modalities
version improves over 6% on Success Rate, which indicates
increasing modalities number also contribute to final perfor-
mance. The 18 modalities version is still much better than
other methods, which indicates modality number is not the
key impact for performance.
Sparse Interaction. We compare the performance of plan-
ning queries with global and sparse interactions of image
features. In the Global setting, considering memory con-
straints, we employ global attention, where the planning
query interacts with 1/16 downsample image features. In
contrast to Sparse setting, we utilize the proposed planning
deformable attention to dynamically sample image features
around trajectory points for interaction. As shown in Tab. 6,
the Sparse setting achieve better driving, demonstrating that
sparse local interactions can effectively learn latent scene
representations, which is more beneficial for closed-loop
systems