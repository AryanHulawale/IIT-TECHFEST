# VoiceSafe: Acoustic-Only Borrower State Detection with a Distress-First Guardrail

**Theme 1: Debt Collections | Problem 1: Paralinguistic State Detection from Voice, Not Transcript**

> VoiceSafe estimates a borrower's emotional state from **how they sound, not what they say**, and wraps those estimates in a deterministic safety layer that guarantees distressed borrowers are handed to a human and never pressured.

---

## Table of Contents

1. [Understanding the Challenge](#1-understanding-the-challenge)
2. [System Architecture (One Big Diagram)](#2-system-architecture-one-big-diagram)
3. [Component Deep Dive](#3-component-deep-dive)
4. [Guardrail Policy Specification](#4-guardrail-policy-specification)
5. [Mapping to Minimum Viable Scope](#5-mapping-to-minimum-viable-scope)
6. [Stretch Ambitions](#6-stretch-ambitions)
7. [Expected Impact](#7-expected-impact)
8. [Novelty](#8-novelty)
9. [Evaluation Plan](#9-evaluation-plan)
10. [Responsible Design](#10-responsible-design)
11. [Feasibility and Risks](#11-feasibility-and-risks)
12. [Build Plan and Proposed Repository Layout](#12-build-plan-and-proposed-repository-layout)

---

## 1. Understanding the Challenge

A transcript records what a borrower said but loses how they said it. "I'll pay on Friday" can come from a calm borrower with a plan, an anxious one buying time, or someone in distress agreeing just to end the call. Transcripts also degrade on noisy telephony and code-mixed Hindi-English speech, and they invite keyword-based logic that is easy to game and hard to defend.

Two things make this problem different from standard emotion recognition:

- **The costs are asymmetric.** Missing a distressed borrower causes real harm and regulatory exposure. An unnecessary handoff costs a few minutes of human time.
- **The system is a safety mechanism, not a classifier with a UI.** The decision layer matters as much as the model.

**Design principle:** *the model proposes, the guardrail disposes.* ML outputs are probabilistic signals. A deterministic, auditable policy makes every action decision, and it errs toward the human.

---

## 2. System Architecture (One Big Diagram)

The diagram renders natively on GitHub. Solid arrows are the real-time path, dashed arrows are offline or governance flows.

```mermaid
flowchart TB

    %% ============ INPUT ============
    subgraph IN["0. CALL INGESTION (borrower audio channel only, no ASR, no lexical content)"]
        direction LR
        TEL["Live call audio<br/>8 kHz telephony or VoIP<br/>dual-channel preferred"]
        STR["Streaming buffer<br/>20 ms frames"]
        TEL --> STR
    end

    %% ============ PERCEPTION ============
    subgraph PERC["1. PERCEPTION AGENT: make the audio usable and trustworthy"]
        direction TB
        QA["Audio Quality Estimator<br/>SNR, clipping, packet loss,<br/>codec detection"]
        VAD["Voice Activity Detection"]
        DIA["Speaker Diarization<br/>borrower vs collector"]
        NS["Noise Suppression<br/>and dereverberation"]
        WIN["Windowing<br/>2-3 s, 50% overlap"]
        TT["Turn-Taking Parser<br/>detects payment-ask turn,<br/>measures response latency"]
        BG["Third-party / background<br/>speaker detector"]
        QA --> NS
        VAD --> DIA
        DIA --> NS
        NS --> WIN
        DIA --> TT
        DIA --> BG
    end

    %% ============ ASSESSMENT ============
    subgraph ASSESS["2. ASSESSMENT AGENT: acoustic-only state estimation"]
        direction TB

        subgraph FE["Feature Extraction (two parallel branches)"]
            direction LR
            SSL["Self-supervised speech encoder<br/>WavLM / XLS-R class<br/>multilingual, fine-tuned<br/>with lightweight adapters"]
            PRO["Interpretable prosody extractor<br/>F0 contour, jitter, shimmer,<br/>energy, speech rate,<br/>pause structure, HNR"]
        end

        FUS["Fusion layer<br/>attention pooling +<br/>prosodic feature concat"]
        BASE["Within-call baseline adapter<br/>borrower compared to<br/>own first 30-60 s of voice"]

        subgraph HEADS["Task Heads"]
            direction LR
            H1["Arousal / Valence<br/>dimensional regression"]
            H2["Discrete state head<br/>calm, anxious, distressed,<br/>angry, resigned, evasive"]
            H3["Commitment Credibility head<br/>runs on payment-ask response<br/>latency, hesitation, pitch contour,<br/>vocal tension"]
        end

        CAL["Calibration and Uncertainty<br/>temperature scaling,<br/>conformal intervals,<br/>per-output confidence"]
        TRD["Trend tracker<br/>rolling arousal/valence slope,<br/>sustained-state counters"]

        SSL --> FUS
        PRO --> FUS
        FUS --> BASE
        BASE --> H1
        BASE --> H2
        BASE --> H3
        H1 --> CAL
        H2 --> CAL
        H3 --> CAL
        CAL --> TRD
    end

    %% ============ GUARDRAIL ============
    subgraph GUARD["3. GUARDRAIL AGENT: deterministic, rule-based, cannot be overridden by ML"]
        direction TB
        R1{"Distress probability<br/>above threshold?"}
        R2{"Sustained high arousal +<br/>negative valence trend?"}
        R3{"Low confidence OR<br/>poor audio quality OR<br/>diarization uncertain?"}
        R4{"Third party or<br/>crying/silence detected?"}
        FS["FAIL-SAFE RULE<br/>uncertainty is treated<br/>as potentially distressed"]
        LATCH["LATCH<br/>once flagged, call cannot<br/>be auto-cleared"]
        TIER["Tiered response engine<br/>Tier 0: continue<br/>Tier 1: soften and coach<br/>Tier 2: human handoff"]
        PL["PRESSURE LOCK<br/>suppress escalation scripts,<br/>urgency prompts, consequence<br/>language, repeat-ask loops"]
        CRED["Credibility gate<br/>credibility score informs<br/>follow-up scheduling only,<br/>never pressure intensity"]

        R1 -->|yes| TIER
        R2 -->|yes| TIER
        R3 -->|yes| FS
        R4 -->|yes| FS
        FS --> TIER
        TIER -->|Tier 2| LATCH
        LATCH --> PL
        R1 -->|no| CRED
    end

    %% ============ EXPLAINER ============
    subgraph EXPL["4. EXPLAINER AND AUDIT AGENT"]
        direction TB
        RC["Reason-code generator<br/>e.g. sustained pitch elevation +<br/>shortened pauses + vocal tremor"]
        AUD["Immutable audit log<br/>scores, confidence, rule fired,<br/>action taken, model version,<br/>threshold version"]
        RC --> AUD
    end

    %% ============ OUTPUTS ============
    subgraph OUT["5. DOWNSTREAM ACTIONS AND CONSUMERS"]
        direction TB
        HQ["Human specialist queue<br/>warm handoff with context card"]
        CC["Collector console<br/>live state, coaching cues,<br/>pressure-lock indicator"]
        DLR["Dialer / script engine<br/>receives LOCK signal,<br/>escalation content disabled"]
        SUP["Supervisor dashboard<br/>risk timeline per call,<br/>subgroup monitoring"]
        CMP["Compliance review store<br/>regulator-ready trail"]
    end

    %% ============ OFFLINE ============
    subgraph OFF["6. OFFLINE: TRAINING, CALIBRATION, GOVERNANCE"]
        direction TB
        DS["Data sources<br/>IEMOCAP, MSP-Podcast, CREMA-D,<br/>Indic emotion corpora,<br/>simulated collection calls"]
        AUGM["Augmentation<br/>8 kHz codecs, noise,<br/>reverb, packet loss"]
        TRN["Training pipeline<br/>SSL pretrain, multi-task fine-tune,<br/>domain adaptation"]
        THR["Threshold calibration<br/>fixed distress-recall target<br/>at acceptable handoff rate,<br/>set per audited subgroup"]
        EVAL["Evaluation harness<br/>CCC, macro-F1, ECE, AUC,<br/>subgroup recall, robustness"]
        RED["Red-team suite<br/>masked emotion, silent crying,<br/>sarcasm, background voices,<br/>adversarial tone control"]
        REG["Model and policy registry<br/>versioned, signed,<br/>human-approved release"]
        DS --> AUGM --> TRN --> EVAL
        EVAL --> THR
        RED --> EVAL
        THR --> REG
    end

    %% ============ MAIN FLOW ============
    STR --> QA
    STR --> VAD
    WIN --> SSL
    WIN --> PRO
    TT -->|payment-ask segment| H3
    QA -->|quality score| CAL
    QA -->|quality score| R3
    BG --> R4
    CAL -->|confidence| R3
    TRD --> R1
    TRD --> R2

    PL --> DLR
    TIER -->|Tier 1| CC
    TIER -->|Tier 2| HQ
    LATCH --> HQ
    CRED --> CC

    TIER --> RC
    FS --> RC
    PL --> RC
    RC --> CC
    AUD --> CMP
    AUD --> SUP

    %% ============ GOVERNANCE (dashed) ============
    REG -.->|signed model weights| SSL
    REG -.->|thresholds and rules| GUARD
    SUP -.->|subgroup drift alerts| EVAL
    CMP -.->|reviewed outcomes,<br/>kept vs broken promises| TRN
    HQ -.->|human labels<br/>on flagged calls| TRN

    %% ============ STYLES ============
    classDef safety fill:#fde8e8,stroke:#c0392b,stroke-width:2px,color:#000;
    classDef ml fill:#e8f1fd,stroke:#2c6fbb,stroke-width:1.5px,color:#000;
    classDef perc fill:#eef7ec,stroke:#3b8a3e,stroke-width:1.5px,color:#000;
    classDef out fill:#fff6e0,stroke:#c28a00,stroke-width:1.5px,color:#000;
    classDef off fill:#f1ecf8,stroke:#6c4ba0,stroke-width:1.5px,color:#000;

    class R1,R2,R3,R4,FS,LATCH,TIER,PL,CRED safety;
    class SSL,PRO,FUS,BASE,H1,H2,H3,CAL,TRD ml;
    class QA,VAD,DIA,NS,WIN,TT,BG perc;
    class HQ,CC,DLR,SUP,CMP,RC,AUD out;
    class DS,AUGM,TRN,THR,EVAL,RED,REG off;
```

### How to read the diagram

| Colour | Meaning |
|---|---|
| Green | Perception: signal conditioning and structure detection |
| Blue | Assessment: learned models (probabilistic) |
| Red | Guardrail: deterministic safety logic (authoritative) |
| Amber | Outputs, explainability, and audit |
| Purple | Offline training, calibration, and governance |

**Three properties the diagram is designed to make visible:**

1. **The ML never talks to the dialer directly.** Every action passes through the Guardrail Agent.
2. **Uncertainty feeds the guardrail.** Audio quality and model confidence route to the fail-safe rule, so "I don't know" becomes "ask a human".
3. **Every action is explained and logged.** Reason codes and the audit store sit on every decision path.

---

## 3. Component Deep Dive

### 3.1 Perception Agent

| Module | Purpose | Notes |
|---|---|---|
| Audio Quality Estimator | Scores SNR, clipping, packet loss, codec | Quality score propagates to calibration and guardrail |
| VAD | Finds speech regions | Streaming, low latency |
| Diarization | Separates borrower from collector | Uncertain diarization triggers fail-safe |
| Noise suppression | Cleans borrower channel | Evaluated for whether it removes affect cues |
| Windowing | 2-3 s windows, 50% overlap | Balances latency and context |
| Turn-Taking Parser | Finds payment-ask turns from turn structure alone, with no transcript | Measures response latency and overlap |
| Background-speaker detector | Flags a third party or a crying or silent borrower | Feeds fail-safe |

### 3.2 Assessment Agent

- **Encoder branch:** multilingual self-supervised encoder (WavLM / XLS-R class), fine-tuned with lightweight adapters so it adapts with limited labels.
- **Prosody branch:** interpretable features (F0, jitter, shimmer, energy, speech rate, pause structure, HNR). These keep the system explainable and provide a robust fallback when the encoder is uncertain.
- **Fusion:** attention pooling over encoder frames, concatenated with prosodic statistics.
- **Within-call baseline adapter:** normalises against the borrower's own early speech, so a naturally loud or fast speaker is not misread as distressed.
- **Heads and outputs:**

| Output | Type | Detail |
|---|---|---|
| Arousal | Regression | Continuous, calibrated interval |
| Valence | Regression | Continuous, calibrated interval |
| Discrete state | 6-class | calm, anxious, distressed, angry, resigned/withdrawn, evasive |
| Commitment credibility | Score 0-1 | Computed on payment-ask response; trained against kept vs. broken promises |
| Confidence | Per output | Temperature scaling and conformal intervals |

### 3.3 Guardrail Agent

A small, fully deterministic policy engine. It is versioned, unit-testable, and independent of model quality. See Section 4.

### 3.4 Explainer and Audit Agent

- Converts the triggering signals into acoustic reason codes (for example, `PITCH_ELEVATED + PAUSES_SHORTENED + TREMOR`).
- Writes an immutable record per decision: scores, confidence, rule fired, action, model and threshold versions.

### 3.5 Downstream consumers

- **Human specialist queue:** warm handoff with a context card (state trend, reason codes, no content from the call required).
- **Collector console:** live state, coaching cues, and an unmistakable pressure-lock indicator.
- **Dialer / script engine:** receives a LOCK signal that disables escalation content.
- **Supervisor dashboard and compliance store:** risk timelines, subgroup monitoring, regulator-ready trail.

---

## 4. Guardrail Policy Specification

### 4.1 Rules

| ID | Condition | Action |
|---|---|---|
| G1 | P(distressed) ≥ θ_d | Tier 2: immediate human handoff, latch, pressure lock |
| G2 | Rolling arousal high AND valence negative for ≥ N windows | Tier 2 |
| G3 | Early warning: P(anxious or distressed) ≥ θ_w | Tier 1: soften, coaching cue, tighten monitoring |
| G4 | Model confidence below θ_c OR audio quality below θ_q | Fail-safe: treat as potentially distressed, Tier 1, escalate to Tier 2 if persistent |
| G5 | Diarization uncertain, third party detected, or crying/silence detected | Fail-safe, as G4 |
| G6 | Any flag raised | Latch: call cannot be auto-cleared, only a human can clear |
| G7 | Tier 2 active | Pressure lock: no escalation scripts, no urgency prompts, no consequence language, no repeat-ask loops |
| G8 | Credibility score available | May schedule follow-up timing only; **never** used to increase pressure |

### 4.2 Invariants (tested as properties)

- **I1.** No path from a distress flag to a pressure action exists.
- **I2.** Abstention routes to the human, never to the pressure path.
- **I3.** A latched call cannot return to Tier 0 without human clearance.
- **I4.** Detected vulnerability is never an input to any pressure-tuning logic.
- **I5.** Every action has a logged reason code.

### 4.3 Tier state machine

```mermaid
stateDiagram-v2
    [*] --> Tier0_Continue
    Tier0_Continue --> Tier1_Soften: G3 or G4 or G5
    Tier1_Soften --> Tier0_Continue: confidence restored and no warning for M windows
    Tier1_Soften --> Tier2_Handoff: G1 or G2 or persistent G4/G5
    Tier0_Continue --> Tier2_Handoff: G1 or G2
    Tier2_Handoff --> Tier2_Handoff: latched, pressure lock on
    Tier2_Handoff --> Cleared: human clearance only
    Cleared --> [*]
```

---

## 5. Mapping to Minimum Viable Scope

| MVP requirement | VoiceSafe component |
|---|---|
| Arousal and valence estimation | Assessment Agent regression heads |
| Discrete emotional states | Six-class head with calibrated probabilities |
| Commitment credibility | Payment-ask credibility head, gated by the Turn-Taking Parser |
| Distressed borrowers handed to a human, never pressured | Guardrail Agent: G1-G7, latch, pressure lock, invariants I1-I5 |

---

## 6. Stretch Ambitions

- Within-call baseline adaptation, so each borrower is compared against their own voice
- Trajectory modelling across multiple calls
- Real-time agent coaching cues such as "slow down" or "soften tone"
- Distilled models for on-device or edge inference with sub-300 ms latency
- Cross-lingual adaptation to Indic languages with limited labels
- A supervisor dashboard showing risk timelines per call

---

## 7. Expected Impact

- Fewer harassment complaints and stronger alignment with fair-practices expectations for collections
- Protection of vulnerable borrowers at the moment it matters
- Better recovery quality, since credible commitments are separated from empty ones
- Lower agent burnout, through earlier de-escalation
- A defensible audit trail for regulators

---

## 8. Novelty

- **Transcript-free by design.** Content cannot be gamed, and the system works where ASR fails.
- **A guarantee-oriented guardrail.** The target is a fixed distress-recall level at an acceptable handoff rate, with fail-safe behaviour built in.
- **Credibility modelled separately from emotion.** A calm voice is not the same as a credible promise.
- **Uncertainty as a safety input.** Abstention routes to the human, never to the pressure path.
- **Emotion used only to protect.** Detected vulnerability can never be used to tune pressure.

---

## 9. Evaluation Plan

| Layer | Metrics and method |
|---|---|
| Model quality | CCC for arousal and valence, macro-F1 for discrete states, expected calibration error. Credibility: AUC against kept-promise outcomes where available, or against annotated simulated calls |
| Guardrail quality | Distress recall at a fixed false-handoff rate, missed-distress rate by subgroup, time-to-handoff |
| Robustness | 8 kHz telephony codecs, background noise, accent and language shift, speaker-independent and cross-corpus splits |
| Baselines and ablations | Transcript-only vs. acoustic-only vs. fused; encoder-only vs. encoder plus prosodic features; with and without baseline adapter |
| Red-team scenarios | Suppressed emotion, silent crying, sarcasm, third party in background, adversarial tone masking |
| Policy tests | Property-based tests for invariants I1-I5 on simulated score streams |

**Data:** public emotion corpora (IEMOCAP, MSP-Podcast, CREMA-D, plus Indic-language sets) for pretraining and benchmarking, and scripted, simulated collection calls for domain-specific evaluation.

---

## 10. Responsible Design

- **Fairness.** We report recall and false-handoff rates across gender, accent, language, and age bands, set thresholds per audited subgroup, and never infer demographics.
- **Privacy.** Processing is on-premise or at the edge. Raw audio is not retained, only scores and embeddings. Consent and disclosure follow RBI guidance and the DPDP Act, 2023.
- **Explainability.** Every handoff carries human-readable acoustic reason codes.
- **Safety.** A human is always in the loop for flagged calls, and the system supports the collector rather than replacing them. Outputs are probabilistic signals, not diagnoses of mental state.

---

## 11. Feasibility and Risks

| Risk | Mitigation |
|---|---|
| Scarce labelled real-world data, acted vs. spontaneous gap | Self-supervised pretraining, weak labels, simulated calls, domain adaptation |
| Telephony noise and codec loss | Codec augmentation, noise-robust training, quality-aware confidence |
| Cultural and linguistic variation in expression | Multilingual encoder, per-group calibration |
| Over-triggering and handoff fatigue | Tiered response (soften, then handoff), threshold tuning on the recall/handoff trade-off |
| Latency | Distilled encoder and streaming inference |
| Noise suppression erasing affect cues | Ablate with and without suppression; feed quality score to guardrail |

The MVP relies on pretrained encoders and standard fine-tuning, so it is achievable in the hackathon timeframe. The deterministic guardrail is lightweight and can be built and tested independently of model quality.

---

## 12. Build Plan and Proposed Repository Layout

### Suggested phases

| Phase | Deliverable |
|---|---|
| 1 | Perception pipeline plus prosody features on public corpora |
| 2 | Encoder fine-tune, arousal/valence and discrete heads, calibration |
| 3 | Guardrail engine with invariant tests, wired to simulated score streams |
| 4 | Credibility head on simulated payment-ask calls |
| 5 | Explainer, audit log, and demo console |
| 6 | Robustness and red-team evaluation, subgroup report |

### Layout

```
voicesafe/
├── perception/        # VAD, diarization, quality, turn-taking, windowing
├── assessment/        # encoder, prosody, fusion, heads, calibration
├── guardrail/         # rules, tiers, latch, pressure lock (no ML imports)
├── explain/           # reason codes, audit logger
├── console/           # collector and supervisor demo UI
├── training/          # datasets, augmentation, fine-tuning scripts
├── eval/              # metrics, subgroup reports, red-team suite
├── configs/           # signed thresholds and policy versions
└── tests/             # invariant and property-based tests
```

> **Note:** `guardrail/` deliberately has no dependency on `assessment/` internals. It consumes only a typed score-and-confidence interface, which keeps the safety layer independently testable and auditable.
