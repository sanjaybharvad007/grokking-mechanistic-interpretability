/** Shape of results/explorer_data.json, written by grokking/report/explorer.py. */
export interface Snapshot {
  epoch: number;
  /** Share of the embedding's non-constant norm at each frequency 1..(p-1)/2. Sums to 1. */
  spectrum: number[];
  train_loss: number;
  test_loss: number;
  restricted_loss: number;
  excluded_loss: number;
  train_acc: number;
  test_acc: number;
  key_share: number;
  clock_explained: number;
  weight_norm: number;
}

export interface History {
  epoch: number[];
  train_loss: number[];
  test_loss: number[];
  train_acc: number[];
  test_acc: number[];
}

export interface ExplorerData {
  p: number;
  operation: string;
  train_fraction: number;
  memorise_epoch: number | null;
  grok_epoch: number | null;
  key_frequencies: number[];
  history: History;
  snapshots: Snapshot[];
  neurons: { best_frequency: number[]; best_share: number[] };
}

export type Phase = "memorisation" | "circuit formation" | "cleanup" | "generalised";
