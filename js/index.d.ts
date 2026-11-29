export type Label =
  | "private_person"
  | "private_address"
  | "private_email"
  | "private_phone"
  | "private_url"
  | "private_date"
  | "account_number"
  | "secret";

export interface Span {
  start: number;
  end: number;
  label: Label;
  text: string;
}

export interface Entity {
  placeholder: string;
  label: Label;
  text: string;
}

export interface DetectOptions {
  labels?: readonly Label[];
}

export interface MaskOptions extends DetectOptions {
  /** Spans to mask instead of the built-in rules, such as rule spans plus model spans. Overlapping spans are merged. */
  spans?: ReadonlyArray<{ start: number; end: number; label: Label }>;
}

export declare const LABELS: readonly Label[];
export declare function detect(text: string, options?: DetectOptions): Span[];
export declare function mask(text: string, options?: MaskOptions): { text: string; entities: Entity[] };
export declare function unmask(text: string, entities: readonly Entity[]): string;
