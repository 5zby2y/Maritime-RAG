const paths: Record<string, string> = {
  ship: 'M12 3v8m-5 1V6h10v6M3 13l9-3 9 3-3 6H6l-3-6Zm-1 8c2 1 3 1 5 0 2 1 3 1 5 0 2 1 3 1 5 0 2 1 3 1 5 0',
  route: 'M5 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4Zm14-10a2 2 0 1 0 0-4 2 2 0 0 0 0 4ZM7 17h4a3 3 0 0 0 3-3v-2a3 3 0 0 1 3-3h0',
  targets: 'M12 3 5 19l7-3 7 3-7-16Z',
  nogo: 'M12 3 4 7v5c0 5 3.4 8.7 8 9.8 4.6-1.1 8-4.8 8-9.8V7l-8-4Zm-3.5 9h7',
  ais: 'M12 12m-2 0a2 2 0 1 0 4 0 2 2 0 1 0-4 0M6.3 6.3a8 8 0 0 0 0 11.4M17.7 6.3a8 8 0 0 1 0 11.4M9.2 9.2a4 4 0 0 0 0 5.6M14.8 9.2a4 4 0 0 1 0 5.6',
  typhoon: 'M12 12m-3 0a3 3 0 1 0 6 0 3 3 0 1 0-6 0M12 3c4.5 0 7.5 3.5 7.5 7.5M12 21c-4.5 0-7.5-3.5-7.5-7.5M21 12c0 4-3 7-7 7M3 12c0-4 3-7 7-7',
  audit: 'M9 5H7a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2M9 5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2M9 5h6m-6 7 2 2 4-4m-6 6h6',
  layers: 'm12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5',
  crosshair: 'M12 12m-6 0a6 6 0 1 0 12 0 6 6 0 1 0-12 0M12 2v4m0 12v4M2 12h4m12 0h4',
  compass: 'M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Zm3.5 6.5-2.2 5.3-5.3 2.2 2.2-5.3 5.3-2.2Z',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  arrow: 'm5 12 7-7 7 7M12 5v15',
  chevronDown: 'm6 9 6 6 6-6',
  chevronLeft: 'm15 18-6-6 6-6',
  swap: 'M7 16V4m0 0L3 8m4-4 4 4M17 8v12m0 0 4-4m-4 4-4-4',
  download: 'M12 4v11m0 0-4-4m4 4 4-4M4 19h16',
  ruler: 'M3 17 17 3l4 4L7 21H3v-4Zm5.5-7.5 2 2m1.5-5.5 2 2m-8.5 8.5 2 2',
  play: 'M7 5.5v13l11-6.5-11-6.5Z',
  pause: 'M7 5h3.5v14H7V5Zm6.5 0H17v14h-3.5V5Z',
  chartLine: 'M3 19h18M5 15l4-5 4 3 6-7',
  clock: 'M12 12m-9 0a9 9 0 1 0 18 0 9 9 0 1 0-18 0M12 7v5l3.5 2',
  sparkle: 'M12 3l2.2 5.8L20 11l-5.8 2.2L12 19l-2.2-5.8L4 11l5.8-2.2L12 3Z',
  close: 'm6 6 12 12M18 6 6 18',
  file: 'M14 3H5v18h14V8l-5-5Zm0 0v5h5M8 12h8m-8 4h6',
  tool: 'm14 6 4 4 3-3a6 6 0 0 1-8 7l-6 7-4-4 7-6a6 6 0 0 1 7-8l-3 3Z',
  copy: 'M8 8h12v13H8zM16 8V3H3v13h5',
  check: 'M5 13l4 4L19 7',
  search: 'M16 16l5 5',
  map: 'M9 4 3 7v13l6-3 6 3 6-3V4l-6 3-6-3Zm0 0v13m6-10v13',
  rectSelect: 'M4 4h4M16 4h4M4 4v4M20 4v4M4 20h4M16 20h4M4 16v4M20 16v4M8 8h8v8H8z',
  bookmark: 'M6 4h12v17l-6-4-6 4V4Z',
  eye: 'M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6Zm10-2.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5Z',
  eyeOff: 'M3 3l18 18M10.6 10.6a2.5 2.5 0 0 0 2.8 2.8M6.2 6.2C3.8 7.8 2 12 2 12s3.5 6 10 6c1.9 0 3.6-.5 5-1.3M9.9 4.2A10.7 10.7 0 0 1 12 4c6.5 0 10 8 10 8a17 17 0 0 1-2.5 3.6',
  filter: 'M3 5h18l-7 8v6l-4-2v-4L3 5Z',
  stepBack: 'M6 6v12M18 6l-9 6 9 6V6Z',
  stepForward: 'M18 6v12M6 6l9 6-9 6V6Z',
  arrowLeft: 'M19 12H5m0 0 6-6m-6 6 6 6',
  calendar: 'M7 3v3m10-3v3M4 9h16M5 5h14a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1Z',
  wind: 'M3 8h11a3 3 0 1 0-3-3M3 12h15a3 3 0 1 1-3 3M3 16h8a2.5 2.5 0 1 1-2.5 2.5',
};

export default function Icon({ name }: { name: string }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
      {name === 'globe' ? (
        <>
          <circle cx="12" cy="12" r="9" />
          <ellipse cx="12" cy="12" rx="4" ry="9" />
          <path d="M3 12h18" />
        </>
      ) : (
        <>
          {name === 'search' && <circle cx="10.5" cy="10.5" r="6.5" />}
          <path d={paths[name] || paths.ship} />
        </>
      )}
    </svg>
  );
}
