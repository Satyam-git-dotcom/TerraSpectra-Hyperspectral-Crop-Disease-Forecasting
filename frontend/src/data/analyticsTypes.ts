export interface ModelBenchmarkEntry {
  model_type: string;
  architecture: string;
  checkpoint: string;
  checkpoint_epoch: number;
  checkpoint_size_kb: number;
  total_parameters: number;
  avg_inference_ms_per_sample: number;
  loss: number;
  accuracy: number;
  blight_precision: number;
  blight_recall: number;
  blight_f1: number;
  confusion_matrix: number[][];
}

export interface TopAttentionComponent {
  component: string;
  weight: number;
  shift_vs_healthy: number;
}

export interface ViTSpectralAttentionProfile {
  component_labels: string[];
  healthy_sample_count: number;
  blight_sample_count: number;
  healthy_attention_weights: number[];
  blight_attention_weights: number[];
  blight_minus_healthy_shift: number[];
  top_blight_components: TopAttentionComponent[];
}

export interface QuadrantRiskEntry {
  id: string;
  code: string;
  name: string;
  crop: string;
  variety: string;
  totalAcres: number;
  healthyAcres: number;
  atRiskAcres: number;
  soilAcres: number;
  riskPercent: number;
  status: string;
}

export interface SpectralCurvesData {
  bandCountTotal: number;
  sampledCount: number;
  wavelengthsNm: number[];
  healthyMean: number[];
  blightMean: number[];
  soilMean: number[];
  diagnostics: {
    redEdgeMeanShift: number;
    swirMoistureMeanShift: number;
  };
}

export interface DegradationTrajectoryPoint {
  dayOffset: number;
  label: string;
  healthyChlorophyllIndex: number;
  untreatedHotspotIndex: number;
  spotTreatedHotspotIndex: number;
  untreatedAffectedAcres: number;
  spotTreatedAffectedAcres: number;
}

export interface DegradationTrajectoryData {
  leadDays: number;
  rgbVisibleStartOffset: number;
  baselineAtRiskAcres: number;
  projectedUntreatedDay0Acres: number;
  projectedTreatedDay0Acres: number;
  points: DegradationTrajectoryPoint[];
}

export interface AnalyticsPayload {
  generatedAt: string;
  parcelSummary: {
    name: string;
    totalAcres: number;
    corridorAcres: number;
    atRiskAcres: number;
    earlyWarningDays: number;
  };
  modelBenchmark: {
    "3dcnn": ModelBenchmarkEntry;
    vit_hybrid: ModelBenchmarkEntry;
  };
  modelComparison: {
    accuracy_delta: number;
    blight_f1_delta: number;
    blight_recall_delta: number;
    parameter_overhead: number;
    winner_by_blight_f1: string;
  };
  vitSpectralAttention: ViTSpectralAttentionProfile;
  quadrantRisk: QuadrantRiskEntry[];
  spectralCurves: SpectralCurvesData;
  degradationTrajectory: DegradationTrajectoryData;
}
