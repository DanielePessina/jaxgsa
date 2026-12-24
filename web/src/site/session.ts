/**
 * Small settings kept in this browser between visits: the study form, the last
 * study, the polynomial order. Uploaded data and results are never stored.
 * Text goes in and out. The reader checks what it gets.
 */

const PREFIX = "jaxgsa-studio:v2:";

export function load(key: string): string | null {
  try {
    return localStorage.getItem(PREFIX + key);
  } catch {
    // Private browsing can block storage. The page then starts from the defaults.
    return null;
  }
}

export function save(key: string, text: string): void {
  try {
    localStorage.setItem(PREFIX + key, text);
  } catch {
    // Storage blocked or full: the page still works, it just forgets.
  }
}
