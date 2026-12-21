# Balatro 原生观察、动作与计数

实现使用固定的 Jackdaw 0.3.2，vendor commit 为 `0d81301187756917ea4a140a9ccf2531b2974480`，目标规则为原版 1.0.1o；单元测试不等于已完成与原游戏的逐步一致性验证。Python 的 `NativeEnv` 返回具有只读 bytes 后备存储的 NumPy 数组。维护中的张量宽度来自 `env.spec()`，模型与 checkpoint 必须比较完整观察和动作 spec。当前 **schema_version=5、action_version=3**：G=1171，E=96，D=57，I=128，J=8，C=40，center_count=324，默认 K=64、preview_budget=16。单次 vector step 接收每个环境当前候选表中的一个整数索引。v3/v4 checkpoint 的精确续训需要使用对应的旧环境。v5 使用新 run，保留旧实验、模型和配置。[原生 spec](../native/src/lib.rs) · [checkpoint 校验](../balatro_ai/checkpoint.py)

同一规格可以表达 15 牌组 × 8 级赌注任务，普通胜局终点为 Ante 8 Boss；接口覆盖不代表模型已学会全部任务。当前公开记忆实验的固定配方为 [public-memory-base.json](../configs/public-memory-base.json)，学习证据限于 15 牌组的 White Stake。操作入口见 [README](../README.md)，机制、实验记录和运行状态分别见 [GAME-MECHANICS.zh-CN.md](GAME-MECHANICS.zh-CN.md)、[EXPERIMENT-LEDGER.md](EXPERIMENT-LEDGER.md)、[STATUS.md](STATUS.md)。下文的 Stake 是赌注难度，Ante 是局内底注阶段。

## 公开信息边界

真实引擎只执行当前动作并提供公开画面、得分、奖励及终局诊断。每次决策先调用真实游戏的 `player_view`，再用 `Game::from_player_view` 重建一个独立的推演游戏。建立初局、真实游戏种子、候选采样、公开卡牌 ID 密钥及推演种子使用分开的种子流。执行动作后，影子游戏携带已观察到的动作、卡牌对应关系与被销毁牌记录，并按新画面校正。影子自己抽到的牌或商店结果不能覆盖新画面。

候选合法性和预览端点从公开重建计算；新增牌库分组与抽牌概率直接读取公开 JSON，不读取影子抽牌堆的身份或顺序。影子的暗牌、牌堆顺序与未来随机数只是独立假设。观察张量不含种子、卡牌的不透明 ID 或实际隐藏顺序。`encode_public(view, seed, candidates, preview_budget, rounds_beaten, free_moves)` 保留为单画面的无状态编码入口，适合固定公开盘面；它不能自行恢复画面中不存在的历史，不应替代有历史的搜索观察器。该入口的 global[1111] 固定为0，global[1110] 则使用显式传入的免费动作计数。

当前评测搜索使用独立 `PublicObserver`，按 `update(公开视图) → step(已执行的引擎动作) → update(下一公开视图)` 更新。每个分支通过 `fork` 保留历史、公开实体对应关系与已知销毁记录，再由 `encode` 创建独立的公开编码世界。动作后尚未收到新视图时，不能直接编码或复制待校正状态。公开根视图相同但不透明 ID 不同时，可仅按公开对应关系重新映射 ID；没有导入真实或 rollout 隐藏 snapshot 的接口。observer 拒绝单独计数，不悄悄降级成无历史叶子。[Python 接口](../balatro_ai/env.py) · [搜索使用](../balatro_ai/search.py) · [历史和隐藏牌序回归](../tests/test_search.py)

## 张量

| 键 | 类型、形状 | 定义 |
|---|---|---|
| global | float32 [N,1171] | 0:1092 保留 v3 含义；1092:1104 为各牌型本轮使用次数；1104:1110 为公开牌库数量及不确定性；1110/1111 为连续免费动作计数和本局已清除阶段最高值。1112:1171 为采用行动记录的公开记忆。 |
| entities | float32 [N,96,57] | 按手牌、小丑、消耗品、商店牌、商店优惠券、商店补充包、包内牌的顺序连续排列；其后为 Fool 记忆和待触发标签。每区保留游戏原有顺序。96 行共享容量；列56为当前 Pillar 下可见的牌面失效标志。 |
| inventory | float32 [N,128,8] | 公开牌库按完整可见属性元组分组；含总张数与 remaining-view 张数，不含实体指针或暗牌顺序。总张数列为0时是填充行。 |
| candidates | float32 [N,K,40] | 当前决策的语义动作。0:32 保留 v3 含义；32:40 为弃牌条件下的公开抽牌事件。只有 mask 为真的行可选。选中该行即执行 inspect 中对应的 engine_action。 |
| mask | uint8 [N,K] | 1 表示有效候选。 |
| meta | float32 [N,8] | 按顺序为阶段、Stake、牌背、Ante、已打败盲注数、金钱、剩余出牌和弃牌次数。阶段 0–5 依次为选盲注、选手牌、结算、商店、开包和结束。 |
| rewards, terminated, truncated | float32 / bool / bool [N] | 奖励和结束标志对应刚执行的动作。终局行返回同一位置的下一局初始观察。 |

牌背索引按 Red、Blue、Yellow、Green、Black、Magic、Nebula、Ghost、Abandoned、Checkered、Zodiac、Painted、Anaglyph、Plasma、Erratic 排列。终局记录的 `rounds` 是打败的盲注数，跳过盲注不增加该值；`max_ante` 是本局到达过的最大 Ante，`furthest_cleared` 是已实际清除的最高阶段编号，三者不能互换。所有切片均为左闭右开。[张量构造](../native/src/features.rs) · [Python 解包](../balatro_ai/env.py)

### v3 继承特征：全局与公开牌库

旧 v3/action2 为 G=1092、E=96、D=56、C=32，没有独立 inventory 张量。下列旧字段的含义保留在 v4 中；新增内容另见 v4 小节。global[0:235] 来自公开重建游戏的 Jackdaw 全局编码。235 为 Stake/8，236:251 为牌背 one-hot，251/252 为当前/本 Ante 公开 Boss 盲注表 ID 加1再除以32，253 为包剩余选择/5，254 为可结算金额/40，255 为普通概率倍率/4。

256:620 记录公开拥有的所有游戏牌，620:984 只统计牌库查看器中 remaining=true 的牌；两段均使用下列布局。每格为张数/16，保留重复牌及增强的精确可见计数。暗面牌是否计为 remaining 严格沿用游戏公开查看器，轴中没有抽牌顺序或隐藏身份。

| 段内区间 | 牌库统计 |
|---|---|
| 0:70 | 14 种点数 × 5 种花色 |
| 70:210 | 点数 × 10 种增强（未知、基础、Bonus、Mult、Wild、Glass、Steel、Stone、Gold、Lucky） |
| 210:280 | 点数 × 5 种蜡封（无、Red、Blue、Gold、Purple） |
| 280:350 | 点数 × 5 种版本（无、Foil、Holo、Polychrome、Negative） |
| 350:364 | 各点数中同时有红蜡封和 Steel 的张数 |

点数轴依次为未知、2 至 Ace，花色轴依次为未知、Spades、Hearts、Clubs、Diamonds。Stone 的基础点数与花色留在未知格。984:996 为 The Eye 本轮已出过的 12 种牌型，996:1008 为 The Mouth 已锁定的牌型。牌型顺序与候选列 17 相同，标志为 0 或 1。固定评测可以传入独立于真实游戏种子的 public_seeds，各 lane 的候选及推演随机性只由其公开决策种子初始化，因此改变评测 batch 大小或 lane 位置不会改变同一样本。

### v3 继承特征：公开战略信息

| 全局区间 | 定义 |
|---|---|
| 1008:1032 | 24 类**待触发**标签的完整张数/8。与 135:159 的继承历史 bitmap 不同；即使实体队列超过96行，计数仍然完整。 |
| 1032:1044 / 1044:1056 | Small / Big 跳过标签展示的 Orbital 目标牌型 one-hot，无目标时全0。 |
| 1056:1068 / 1068:1080 | `game.last_hand_played` / `most_played_hand` one-hot，分别影响 Blue Seal 和 Telescope 等决策。 |
| 1080–1085 | 依次为 `unused_discards`、整局 `hands_played`、`interest_amount`、`inflation`、`rental_rate`、`bankrupt_at` 的有符号对数。不能用本轮 hands_played 代替 Handy Tag 的整局计数。 |
| 1086 / 1087 | `boss_rerolled` 布尔值 / 本轮 `discards_used` 的有符号对数。 |
| 1088–1091 | 公开 `consumable_usage` 中 tarot、planet、spectral、all 的有符号对数。 |

牌型 one-hot 顺序为 High Card 至 Flush Five，与 984:1008 一致。待触发标签词表按以下固定顺序，实体 center ID 依次为 **300–323**，其计数也按同一顺序：boss、buffoon、charm、coupon、d_six、double、economy、ethereal、foil、garbage、handy、holo、investment、juggle、meteor、negative、orbital、polychrome、rare、skip、standard、top_up、uncommon、voucher（每个键加 `tag_` 前缀）。原有真实 center ID 为1–299，不发生冲突。

Fool 记忆为类型7的单独实体，center 为最后使用的 Tarot/Planet 既有 ID；没有记忆时不产生该实体。待触发标签为类型6、position 为队列中的原位置；因此同数量不同顺序也可区分。两类实体都在物理实体之后加入，原有动作指针不改变。实体截断时可能丢失队列尾部顺序或 Fool 记忆，`overflows` 明确计数；不声称无限标签和小丑容量。

### 实体列

有符号对数为 sign(x) × log(1+abs(x))。缺省数值和未知类别统一为 0，手牌位置从 0 开始。

| 列 | 特征 |
|---|---|
| 0–2 | 类型（0 填充，1 手牌，2 小丑，3 消耗品，4 商店，5 包内牌，6 待触发标签，7 Fool 记忆）、真实公开 center 的目录 ID + 1（未知为0；标签采用300–323独立词表）、区内位置。手牌 center 体现增强牌类型。 |
| 3–7 | 点数/14，花色/4（黑桃、红桃、梅花、方块按 1–4），暗面、减益、强制选择。 |
| 8–11 | 成本和售价的有符号对数，版本/4（Foil、Holo、Polychrome、Negative），蜡封/4（Red、Blue、Gold、Purple）。 |
| 12–17 | 永恒、租赁、易腐、剩余易腐轮数/5，可出售、抖动提示。 |
| 18–23 | ability.mult、x_mult、bonus+perma_bonus、数值 extra 的有符号对数，七个来源区的编号/7，背面形状/4（half、photograph、square、wee）。 |
| 24–36 | 以下公开 ability 独立值的有符号对数，依次为 h_mult、h_x_mult、h_dollars、p_dollars、t_mult、t_chips、h_size、d_size、extra_value、invis_rounds、caino_xmult、yorick_discards、loyalty_remaining。 |
| 37–39 | To Do List 目标牌型/12，固定位置贴纸，extra 对象一层数值成员之和的有符号对数。 |
| 40–53 | extra 对象的独立数值字段，按 mult、chips、x_mult、Xmult、dollars、odds、count、remaining、chip_mod、mult_mod、x_mult_mod、rounds、hand_add、every 的顺序取有符号对数。 |
| 54–55 | 显示中的 Idol、Mail-In Rebate、Ancient Joker、Castle 对应的目标点数/14、花色/4。 |

实体张量压缩了公开 JSON，并未覆盖每个小丑的每个任意嵌套字段。完整公开状态和稀有能力字段可从 inspect 的 view 读取。超过 96 的实体记录在 `overflows` 中，对应候选的实体指针为 −1；原始区内目标仍保留在解释及引擎动作中。

### v4 新增全局、实体与牌库分组

| 位置 | 定义 |
|---|---|
| global 1092:1104 | 12 种牌型的 `hands[类型].played_this_round` 有符号 log1p，顺序为 High Card、Pair、Two Pair、Three of a Kind、Straight、Flush、Full House、Four of a Kind、Straight Flush、Five of a Kind、Flush House、Flush Five。 |
| global 1104 / 1105 / 1106 | 公开牌库总张数 / remaining-view 张数 / 公开 `deck_size` 的 log1p。 |
| global 1107 / 1108 | 暗面手牌张数 / 未解析暗面弃牌张数的 log1p；后者为 max(remaining-view 张数 − deck_size − 暗面手牌数 − 暗面出牌区张数, 0)。 |
| global 1109 | 公开抽牌池确定标志：deck_size 是有效非负整数、与 remaining-view 张数相等，且没有暗面手牌或出牌区牌。池确定不代表所有规则都支持精确概率，仍需看候选列32。 |
| global 1110 | 已连续执行的免费排序或交换次数，限制到0–6后除以6；非免费动作后归零。 |
| global 1111 | 本局已实际清除的最高阶段编号/24。NativeBatch 持续维护；PublicObserver 仅根据连续公开结果更新，fork 保留历史；单画面 encode_public 为0。 |
| entities 56 | v4 曾直接读取可见牌的引擎副本标志；v5 仅在 The Pillar 生效时记录可见游戏牌的公开减益。 |

独立 inventory 按 `(center, rank, suit, edition, seal, perma_bonus)` 的**联合元组**分组，先分组再转 float32；不同永久筹码加成的牌不会因取对数或低精度转换提前合并。不透明 ID、原列表顺序和隐藏位置不参与分组。

| inventory 列 | 定义 |
|---|---|
| 0 | 现有 center 目录 ID +1，未知0。 |
| 1 / 2 | 公开点数/14、花色/4；Stone 的不可见基础点数与花色保持未知。 |
| 3 / 4 | 版本/4、蜡封/4，类别顺序与实体列10/11相同。 |
| 5 | `perma_bonus` 的有符号 log1p。 |
| 6 / 7 | 该完整元组在公开牌库中的总张数/16、remaining-view 张数/16；列6为0定义填充。 |

分组按确定的元组键排序，最多输出128组；超出组数计入 `overflows`。旧边际统计及全局数量仍统计全部公开牌。该容量和 float32 输出精度是表示上限，不声称无限牌库无损。`remaining` 是游戏牌库查看器的公开语义，可能包含尚未揭示的已抽出或已弃暗面牌，因此列7不总等于实际可抽取牌池。

模型对每组属性先做非线性编码，再分别按总张数和 remaining 张数加权求和，并加入绝对数量；不做会抹掉重复张数的平均池化，也不添加牌库行位置编码。结果进入共享全局上下文，用于策略、价值和终局胜负头。完整联合分组修复了旧边际统计中“增强与花色重新配对但边际相同”等碰撞。[模型数据流](../balatro_ai/model.py) · [原生验证报告](research/public-memory-native-report.md)

### v5 公开行动记忆

| 位置 | 定义 |
|---|---|
| global 1112 / 1113 | 已确认使用 Ectoplasm 的次数取 log1p / 计数是否完整。使用前的公开动作目标必须是 Ectoplasm，随后整局 Spectral 使用数增加 1。中途接入且已有 Spectral 使用记录时，累计数只是已见下界。 |
| global 1114 / 1115 | 已确认 Gros Michel 灭绝 / 是否有确定结论。正常对局中公开出现 Cavendish，或打牌清盲时两个公开小丑行均正面且 Gros Michel 数量减少，才判定为已灭绝。隐藏结果可使此前的“尚未灭绝”变为未知；卖出和使用 Hex 不产生灭绝证据。 |
| global 1116:1168 | 本 Ante 已观察的出牌次数，按黑桃、红桃、梅花、方块和各花色的 2 到 A 顺序分 52 桶，每桶取 log1p。每次打出均计数，包括没有计分的牌。 |
| global 1168 / 1169 | 出牌时显示为 Stone 的次数 / 出牌时暗面或点数花色未知的次数，各取 log1p。 |
| global 1170 | 本 Ante 出牌历史是否完整。中途接入且无法证明此 Ante 尚未出牌时为0，经公开确认的 Boss 清盲时重置为1。取0时各桶仅为已见次数。 |

这些计数从出牌前的显示和随后确认的动作结果计算，Boss 清盲时清空本 Ante 记录。再次打出同一张牌也会累计，出现次数无法唯一标识洗牌后的相同副本。独立画面无法补回过去未观察的动作，搜索分支复制已有记忆。当前接口不单独记录翻牌动画中短暂可见的身份。创建观察、推演或 inspect 之前，在手牌、出牌区、商店与补充包的可见游戏牌上移除内部 `ability.played_this_ante`，并把必填的 `hands_played_at_create` 归零。只有商店区域保留当前购买价和优惠标志；消耗品与小丑持有区保留当前出售价值。其余牌的隐藏旧价格归零。Loyalty Card 只保留效果所需的创建时间相位（对周期取模）和公开倒计数。外部 CPU 推演可以通过 `balatro_native.sanitize_public_view(view_json)` 使用同一过滤。属性保留和暗面回归见 [公开行动测试](../tests/test_public_history_v5.py)。

### 候选列

| 列 | 定义 |
|---|---|
| 0–6 | Jackdaw ActionType 原值 0–22，目标实体行（无目标 −1），至多 5 个手牌实体行（余位 −1）。同一候选的手牌顺序按现有牌序执行。 |
| 7–10 | 得分预览存在、log1p(低分)、log1p(高分)、低分/盲注剩余分（上限 4）。 |
| 11–16 | 选牌数/5，有暗面手牌或小丑、低高分不同、公开排序估计/1000，免费重排标记，原始区内目标/32（缺省 −1）。12 对所有有选牌目标的候选标记暗面条件，不要求已算分；13 只在有预览时使用。 |
| 17–20 | 选中牌的引擎牌型 ID（1 高牌、2 对子、3 两对、4 三条、5 顺子、6 同花、7 葫芦、8 四条、9 同花顺、10 五条、11 同花葫芦、12 同花五条；无选牌 0），留下的钢牌/Baron 国王牌效果计数含红蜡封重复、除以 8，保守公开确定分标志，计分牌数/5。弃牌的 17 表示被弃牌本身形成的牌型。 |
| 21–25 | 本 Ante 小盲注及大盲注的公开跳过标签目录编号+1 再除以 24，补充包类型/5（Arcana、Celestial、Spectral、Standard、Buffoon），log1p(大盲注和 Boss 目标分)。 |
| 26–31 | Small / Big Orbital 目标牌型编号/12（无目标0）；单个 Garbage Tag 对应 unused_discards 的有符号对数；单个 Handy Tag 对应整局 hands_played 的有符号对数；单个 Skip Tag 对应 `5*(skips+1)` 的有符号对数；待触发 Double Tag 数量/8。这些单标签数值不包含 Double Tag 的额外复制。 |
| 32 | 弃牌条件概率的精确支持标志。仅 Discard 候选可能为1。 |
| 33 | 该弃牌后的实际补牌数/5，欠满手牌时可大于1。 |
| 34 | 对每个单一目标花色分别计算“留下的牌与新抽牌中至少有5张该花色”的概率，再取最大值；有效 Four Fingers 时阈值为4。 |
| 35–37 | 对每个单一点数分别计算至少有2、3、4张该点数的概率，各自取最大值。 |
| 38 | 对每个连续点数窗口分别计算窗口中所有点数都出现的概率，再取最大值；普通窗口长5，Four Fingers 为4。 |
| 39 | 公开抽牌池未知标志；与规则不受支持分开表示。 |

### v4 弃牌条件概率与支持边界

列34–38描述下一手牌中某种可选图案是否存在，都是**单一目标事件的最大概率**，不是所有目标的并集、最终最佳牌型分类概率、期望得分或胜率。例如两个各25%的目标，最大值仍是25%，不能写成50%。已经留有某目标图案时，即使补牌数为0，该目标概率也可为1。单点数/花色使用不放回超几何尾概率，顺子窗口使用缺失点数组的容斥；包括 Ace 低端和高端窗口，不允许 K-A-2 环绕。每个决策按不同实际补牌数预计算，float64 计算后输出 float32。[实现](../native/src/public_draw.rs)

普通补牌数为 `min(deck_size, max(hand_limit − 留下张数, 0))`，不能直接用弃牌张数代替；超额手牌可补0张，欠满手牌可补超过5张，牌库耗尽会限制数量。有效且未 disabled 的 Serpent 在每次弃牌后补 `min(deck_size, 3)`，包括第一次弃牌；开局首次发牌仍按正常规则。disabled 的 Serpent 使用普通补牌。零手牌上限且已无留牌时引擎先结束该轮，补牌数为0。

当前精确概率只支持普通点数/花色规则与 Four Fingers；以下情况令列32及列33–38为0占位，不能将占位解释为事件不可能：

- 公开池不确定：暗面手牌、暗面出牌区牌、未解析弃牌，或 remaining-view 与有效 deck_size 不一致。此时列39为1；绝不扣除影子中猜测出的隐藏身份。
- 任意暗面自有小丑，或未减益小丑的身份缺失/未知。这些规则不确定不一定令列39为1。
- 非空 challenge，或有效的 Shortcut、Smeared Joker、Trading Card。Trading Card 的弃牌时销毁及后续影响未模拟，即使某次候选不触发也保守屏蔽；已减益的这三种小丑不施加此限制。
- 当前手牌或 remaining 池中有 Wild、Stone、未知/不支持的牌类型或无效点数花色；即使准备丢掉该牌也保守屏蔽。支持类型为 `c_base`、`m_bonus`、`m_mult`、`m_glass`、`m_steel`、`m_gold`、`m_lucky`。
- 缺失、非有限或超出实现范围的手牌上限；不处于 selecting_hand 阶段；选择不满足候选接口。

支持牌的版本、蜡封、永久筹码和普通计分小丑不改变这些点数/花色事件。已审计的计数型弃牌效果仍支持；Certificate 的首次抽牌条件在真实弃牌已增加 discards_used 后不成立。非 Discard 候选的32:40全部为0。新增动态弃牌或抽牌规则时须重新审计支持边界，不能把当前列表当作任意扩展规则的保证。

### 得分预览（继承 v3）

预算按引擎评分调用次数计算。每个获预览的出牌使用同一影子的两个独立副本，分别运行 `RollBound::Low/High`，预算 16 最多给 8 个候选各一对端点。它不是两次普通随机采样：High 会让机会判定触发，也包括 Glass 破碎等有害事件；两端没有穷举全部隐藏身份或未来路径，因此不是整局收益的数学最坏/最好界。使用 Jackdaw 真实结算逻辑，包含小丑顺序、版本、增强、蜡封、留手和 Boss 效果。[端点语义源码](https://github.com/TylerFlar/jackdaw-balatro/blob/0d81301187756917ea4a140a9ccf2531b2974480/crates/jackdaw-core/src/rng.rs)

列 19 仅在没有暗牌、没有小丑、当前为 Small/Big 且低高分相同的受限制情形标记。其他情况下即便两次结果相同，也只表示在该独立影子和本次端点设定下同分，不保证下一状态相同；含暗牌时尤其不能覆盖所有可能真实分数。该预览提供本次出牌的计分信息，不预知未来抽牌、商店或整局收益。

### 候选裁剪

普通手牌枚举合法的一至五张组合。至多十四张时枚举完整组合，更多手牌时使用前十四张组合及覆盖所有位置的确定性有限抽样。Cerulean Bell 强制牌、消耗品和包内目标约束来自影子的合法性掩码。Jackdaw 的 23 类动作均可表达，可作用于手牌的 UseConsumable、PickPackCard 和 BuyAndUse 均使用引擎的 selection_size 与 usable_with 判定实际目标；Aura 为每张合格无版本手牌提供独立选择，数量仍受总候选上限约束。六个连续免费排序/相邻交换后暂时屏蔽这些动作，下一次非免费动作恢复。

用 Jackdaw 牌型评估处理 Four Fingers、Shortcut、Smeared 等效果；近似排序参考当前牌型等级、计分牌点数与留手钢牌/Baron。保留动作类别、可达牌型、不同出牌张数及有价值留手的一张高牌，然后分配不同实体目标、出牌和弃牌的高优先级部分，最后用独立采样补足多样性。剩余预算有限时，不能保证同一塔罗的全部目标组合或每一种排序。

v4 在动作类别覆盖之后、普通 top-K 填充之前，额外预留最多4个不同的弃牌代表：最佳单花色、单点数对子、单点数三条和单顺子窗口。三条同概率时用四条概率解平局，再使用原有公开排序和确定性 tie 值；同一代表只留一次，概率为0或不受支持的行不占代表名额。它们不增加引擎评分调用，K 和预览预算保持固定。已有引擎牌型评估支持某效果，不等于新增抽牌概率也支持该效果；两种支持边界应分别看待。

v3 在候选保留和预览前加入最多6类公开机制代表：实际计分的 Glass、Red Seal、Polychrome、Mult/Holographic、Photograph 可作用的面牌，以及 Hanging Chad 第一张计分牌上的这些效果。各类按机制数量、原有公开排序及固定 tie 值选代表并去重，留手代表仍靠前；有 Blue Seal 或 Gold 时另保留一个尽量留住这些资源的代表，让“较低分但可以清场并留住经济收益”的选择也获得预览。随后覆盖原有牌型与张数。此处只决定**让哪些动作获得真正引擎评分**，不另写一套 Blueprint/Brainstorm/触发链算分器。物理效果不能保证每种组合最优；Plasma 和复杂小丑机制最终仍以引擎预览为准。`candidate_pruned` 统计生成池中未入表的数量；超大手牌预先省略的组合未计入。

可复现实验：`python -m balatro_ai.experiments.candidates --label local --output runs/experiment1.json.gz`，默认 K=64/128/256 × preview=16/32/64、每点3次计时。固定71个位置（48个机制评分位置、4个低剩余目标的资源保留位置、15牌组开局、4隐藏Boss边界）；原始公开状态、穷举结果、候选、预览、资源保留和成本均写入结果。`balatro_ai/experiments/fixtures/experiment1_baseline_v2.json.gz` 保存改动前结果；`experiment1_schema3.json.gz` 保存匹配的改动后结果。隐藏和机会依赖情况不被标成全知答案，分数覆盖结果不代表整局胜率。

## 奖励、错误和监测

原有稀疏目标保持不变：Φ = 0.17 × min(已打败盲注/24, 1) + 0.025 × clamp(当前筹码/max(当前盲注目标, 1), 0, 1)。普通和步数截断动作的基础奖励为 Φ(next)−Φ(prev)。自然终局取胜为 1−Φ(prev)，失败为 −1−Φ(prev)。Ante 8 Boss 通关即结束。

v4 增加显式配置 `progress_reward_scale`，默认0，必须是有限且位于[0,1]的数。仅在引擎接受且没有公开重建错误的实际清盲动作上，计算 `stage = clamp(3*(清盲前 Ante−1) + slot + 1, 0, 24)`，其中 Small/Big/Boss 的 slot 为0/1/2；维护 `high = max(old_high, stage)`，向基础奖励增加 `scale*(high−old_high)/24`。跳过、出售、免费重排本身没有该奖励，降低 Ante 后重打不超过历史最高阶段的盲注也不会重复得奖。这里度量清除的最高阶段编号，非累计清盲数；跳过后清除更高阶段可能一次提高多个阶段。每局写入 `max_ante`、`furthest_cleared` 和 `progress_reward_scale`。[奖励实现](../native/src/simulation.rs)

时间限制截断在 `final_observations[env]` 中提供终点画面以便 bootstrap。真实引擎拒绝候选时保留错误原因、记入 refusals、结束本局；调和公开状态的错误单列 public_rebuild / rebuild_errors。故障奖励为0，两类故障均不提供 bootstrap 画面。

学习器据此把自然终局、可自举超时与故障删失分开：故障动作不进入有效 PPO 样本，链条在最后已观察的边界切断，自动重置后的首帧不能成为上一局的尾值。整局胜负辅助标签只来自自然终局。宏观/逐动作信用分配作用在同一实际轨迹上，不改变这些环境奖励或信息权限。[采集处理](../balatro_ai/train.py) · [信用实现](../balatro_ai/credit.py)

终局辅助样本使用跨 rollout 的 `OutcomeReservoir`，每局保留初始观察及其后决策的均匀抽样，容量可配置为1–4个状态；每次 update 最多保留1–1024个已完成标签样本。仅自然终局的胜负标签进入辅助损失，超时和故障清空该局待定样本。每份样本独立复制 global、entities、inventory 和存在时的 meta；inventory 按自己的总张数列裁掉填充，批处理时单独补齐，不能借用实体长度，也不能跨自动重置借用下一局牌库。模型重启恢复 model/optimizer/RNG，但新环境批次和终局样本池重新开始；续训记录计入一次 restart。[样本保留](../balatro_ai/ppo.py)

评测的 historical reach 指标来自每局 `max_ante`；旧记录缺少该字段时会明确标记 terminal-Ante 回退。`progress_reward_scale != 0` 的 checkpoint 当前只允许 policy-only 评测：若同时请求非零 search_budget，[evaluate.py](../balatro_ai/evaluate.py) 会直接拒绝，因为搜索尚未实现相同进度奖励目标。训练 resume 也拒绝改变该奖励配置。禁止将带搜索的其他目标结果与这一配置的评测混为一谈。

每步 `stats.decisions` 和 `engine_steps` 只累计真实引擎成功执行的动作。`meaningful_decisions` 还要求选择的动作不是免费重排且存在至少两个非免费候选。预览、重开、被拒绝的动作均不计入实际决策。每步另外报告真正评分次数、实体与牌库分组溢出及候选裁剪数。完整在线 PPO 计时须包含推理、轨迹搬运、优势计算和优化器；保存、面板、评测 I/O 是否包含必须另行声明。候选覆盖、编码速度或前向推理速度都不能单独证明整局胜率或持续训练吞吐。[实验记录](EXPERIMENT-LEDGER.md)

## 2026-11-26：候选表 48 → 52 列（模块 `native-v8c` 起）

- 40:48 是 schema 7 的后果列（见上）。48:52 是「钱」的四列，由原生选项 `money_columns` 打开；关着时恒为零。
- 48、49：有预览的出牌在保底端点和走运端点各挣多少钱（`last_score.dollars / 10`，夹在 ±5）。
- 50、51：买、卖小丑、用消耗牌、兑换优惠券、选包内牌之后，下一回合进账的变化（美元 / 10，夹在 ±5），以及「此数有效」的标记。算法在 `native/src/lookahead.rs` 的 `round_income`。
- 全部在公开重建上按保底端点计算。旧检查点（48 列）要先用 `balatro_ai.experiments.surgery` 加宽，新列输入权重为零。
- `native_digest.rollout(full=True)` 只摘要前 48 列，所以新旧模块的摘要可以直接比。

