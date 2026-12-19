import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import { formatDistanceToNow } from "date-fns";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatRelativeTime(dateStr: string | undefined | null): string {
  if (!dateStr) return "—";
  try {
    // Backend stores UTC without timezone marker — append Z so JS parses as UTC
    const normalized = /[Z+\-]\d{2}:?\d{2}$|Z$/.test(dateStr) ? dateStr : dateStr + "Z";
    return formatDistanceToNow(new Date(normalized), { addSuffix: true });
  } catch {
    return "—";
  }
}
