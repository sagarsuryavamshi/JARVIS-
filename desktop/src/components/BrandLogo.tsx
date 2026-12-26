interface BrandLogoProps {
  size?: "xs" | "sm" | "md" | "lg" | "xl";
  className?: string;
}

const SIZE_MAP = {
  xs: "h-5 w-5 rounded-[5px]",
  sm: "h-7 w-7 rounded-[7px]",
  md: "h-9 w-9 rounded-[9px]",
  lg: "h-14 w-14 rounded-[14px]",
  xl: "h-20 w-20 rounded-[20px]",
};

/** Official J.A.R.V.I.S. / FRIDAY dialogue emblem preserving original warm-ivory artwork. */
export function BrandLogo({ size = "sm", className = "" }: BrandLogoProps) {
  return (
    <img
      src="/branding/logo.png"
      alt="J.A.R.V.I.S. Official Logo"
      draggable={false}
      className={`${SIZE_MAP[size]} shrink-0 object-contain select-none ring-1 ring-black/10 dark:ring-white/10 shadow-sm ${className}`}
    />
  );
}
