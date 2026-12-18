export function getYtDlpAuthArgs(env: Record<string, string | undefined> = process.env): string[] {
  const browser = env.YTDLP_COOKIES_FROM_BROWSER?.trim();
  const file = env.YTDLP_COOKIES_FILE?.trim();
  if (browser && file) {
    throw new Error("Set only one of YTDLP_COOKIES_FROM_BROWSER or YTDLP_COOKIES_FILE.");
  }
  if (browser) return ["--cookies-from-browser", browser];
  if (file) return ["--cookies", file];
  return [];
}

export function describeYtDlpFailure(detail: string): string {
  if (/sign in to confirm you[’']re not a bot/i.test(detail)) {
    return "YouTube requires browser verification. Open the video in your browser and complete its sign-in or verification prompt, then retry with YTDLP_COOKIES_FROM_BROWSER set to that browser (for example: chrome). Alternatively, set YTDLP_COOKIES_FILE to a Netscape-format cookie file. If already configured, refresh that browser session or cookie file and retry.";
  }
  return detail;
}

export function isCaptionRateLimit(detail: string): boolean {
  return detail.split(/\r?\n/).some((line) =>
    /unable to download video subtitles/i.test(line) &&
    /HTTP Error 429\b/i.test(line)
  );
}
