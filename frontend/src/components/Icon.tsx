const paths: Record<string, string> = {
  ship: 'M12 3v8m-5 1V6h10v6M3 13l9-3 9 3-3 6H6l-3-6Zm-1 8c2 1 3 1 5 0 2 1 3 1 5 0 2 1 3 1 5 0 2 1 3 1 5 0',
  plus: 'M12 5v14M5 12h14', trash: 'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 10v7m4-7v7',
  arrow: 'm5 12 7-7 7 7M12 5v15', menu: 'M4 6h16M4 12h16M4 18h16', close: 'm6 6 12 12M18 6 6 18',
  chat: 'M5 4h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H8l-5 3V6a2 2 0 0 1 2-2Z',
  file: 'M14 3H5v18h14V8l-5-5Zm0 0v5h5M8 12h8m-8 4h6',
  tool: 'm14 6 4 4 3-3a6 6 0 0 1-8 7l-6 7-4-4 7-6a6 6 0 0 1 7-8l-3 3Z',
  copy: 'M8 8h12v13H8zM16 8V3H3v13h5', check: 'M5 13l4 4L19 7', search: 'M16 16l5 5',
};
export default function Icon({name}: {name: string}) {
  return <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
    {name === 'globe' ? <><circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/></> :
      <>{name === 'search' && <circle cx="10.5" cy="10.5" r="6.5"/>}<path d={paths[name] || paths.chat}/></>}
  </svg>;
}
