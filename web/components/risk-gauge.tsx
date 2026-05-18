"use client";

import * as React from "react";
import { motion } from "framer-motion";

interface RiskGaugeProps {
  probability: number;
  size?: number;
}

export function RiskGauge({ probability, size = 220 }: RiskGaugeProps) {
  const pct = Math.max(0, Math.min(1, probability));
  const radius = size / 2 - 14;
  const circumference = Math.PI * radius;
  const offset = circumference * (1 - pct);
  const color =
    pct >= 0.7 ? "#dc2626" : pct >= 0.4 ? "#ea580c" : pct >= 0.2 ? "#ca8a04" : "#16a34a";

  return (
    <div className="relative" style={{ width: size, height: size / 2 + 20 }}>
      <svg width={size} height={size / 2 + 14} viewBox={`0 0 ${size} ${size / 2 + 14}`}>
        <path
          d={`M 14 ${size / 2} A ${radius} ${radius} 0 0 1 ${size - 14} ${size / 2}`}
          stroke="currentColor"
          className="text-muted/40"
          strokeWidth="14"
          fill="none"
          strokeLinecap="round"
        />
        <motion.path
          d={`M 14 ${size / 2} A ${radius} ${radius} 0 0 1 ${size - 14} ${size / 2}`}
          stroke={color}
          strokeWidth="14"
          fill="none"
          strokeLinecap="round"
          strokeDasharray={circumference}
          initial={{ strokeDashoffset: circumference }}
          animate={{ strokeDashoffset: offset }}
          transition={{ duration: 0.8, ease: "easeOut" }}
        />
      </svg>
      <div className="absolute inset-x-0 bottom-0 flex flex-col items-center">
        <motion.span
          key={pct}
          initial={{ scale: 0.9, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ duration: 0.3 }}
          className="text-3xl font-bold tabular-nums"
          style={{ color }}
        >
          {(pct * 100).toFixed(1)}%
        </motion.span>
        <span className="text-xs text-muted-foreground">risque de panne 24h</span>
      </div>
    </div>
  );
}
