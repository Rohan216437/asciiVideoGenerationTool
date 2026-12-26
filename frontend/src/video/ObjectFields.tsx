/** What the ASCII part draws when it does not show a video: a word, an image or a 3D model, and a line of text below it. */
import { useEffect, useState } from 'react'
import { get, type KnownObjects } from '../api'
import { Button, Field, useDebounced } from '../ui'

export default function ObjectFields({ text, caption, image, onText, onCaption, onImage }: {
  text: string; caption: string; image?: File | null
  onText: (v: string) => void; onCaption?: (v: string) => void; onImage?: (f: File | null) => void
}) {
  const asked = useDebounced(text.trim(), 300)
  const [known, setKnown] = useState<KnownObjects & { q: string } | null>(null)
  const [thumb, setThumb] = useState('')
  useEffect(() => {
    let old = false
    get<KnownObjects>(`/videos/objects?q=${encodeURIComponent(asked)}`).then((k) => { if (!old) setKnown({ ...k, q: asked }) }, () => {})
    return () => { old = true }
  }, [asked])
  const model = Boolean(image?.name.toLowerCase().endsWith('.glb'))
  useEffect(() => {
    if (!image || model) { setThumb(''); return }
    const url = URL.createObjectURL(image)
    setThumb(url)
    return () => URL.revokeObjectURL(url)
  }, [image, model])

  const answer = model ? 'The 3D model is used: built part by part, turning all the way around.'
    : image ? 'The image is used. It gets cut out from its background and built up as a solid shape.'
    : !text.trim() ? 'One thing in English, for example christmas tree, guitar or butterfly.'
      : known?.q !== text.trim() ? 'Looking it up…'
        : !known.found ? 'Nothing is known by this name. Try a simpler word, or use an image.'
          : known.found.kind !== 'emoji' ? `${known.found.label}: built part by part, turning all the way around.`
            : `${known.found.label}: outline, then shape, then colours.`
  const scene = known?.q === text.trim() && known.found?.prompt
    ? ` Then “${known.found.prompt}”: the scene is chosen from these words when you save.` : ''
  return (
    <div className="space-y-4">
      <Field label="Object" help={<span role="status">{answer}{scene}</span>}>
        <input className="field" value={text} maxLength={200} placeholder="christmas tree, or spaceship : flying through space" onChange={(e) => onText(e.target.value)} />
      </Field>
      <div className="flex flex-wrap items-center gap-2">
        {known?.recipes.map((r) => <Button key={r} small onClick={() => { onText(r); onImage?.(null) }}>{r}</Button>)}
        {onImage && <label className="cursor-pointer text-sm text-accent underline focus-within:outline-2">
          {image ? 'Choose another file' : 'or use an image or a 3D model (.glb)'}
          <input type="file" accept="image/png,image/jpeg,image/webp,image/bmp,image/gif,.glb,model/gltf-binary" className="sr-only"
            onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) onImage(f) }} />
        </label>}
        {image && <>{thumb ? <img src={thumb} alt="Chosen object" className="h-12 rounded border border-line" /> : <span className="font-mono text-sm wrap-anywhere">{image.name}</span>}<Button small onClick={() => onImage?.(null)}>Remove</Button></>}
      </div>
      {onCaption && <Field label="Text below it (optional)" help="Typed letter by letter once the object is finished. The Christmas tree brings its own.">
        <input className="field" value={caption} maxLength={40} placeholder="MERRY CHRISTMAS" onChange={(e) => onCaption(e.target.value)} />
      </Field>}
    </div>
  )
}
