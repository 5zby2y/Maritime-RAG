import { useEffect, useRef } from 'react';

export interface Confirmation { title: string; description: string; run: () => Promise<void> }

export default function ConfirmDialog({confirmation, onClose}: {
  confirmation: Confirmation | null; onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (confirmation) dialog.current?.showModal(); else dialog.current?.close();
  }, [confirmation]);
  return (
    <dialog ref={dialog} className="confirm-dialog" onCancel={e => { e.preventDefault(); onClose(); }} onClick={e => { if (e.target === dialog.current) onClose(); }}>
      <h2>{confirmation?.title}</h2><p>{confirmation?.description}</p><div className="dialog-actions"><button className="text-button" autoFocus onClick={() => onClose()}>取消</button><button className="danger-button" onClick={() => { const action = confirmation?.run; onClose(); void action?.(); }}>确认</button></div>
    </dialog>
  );
}
