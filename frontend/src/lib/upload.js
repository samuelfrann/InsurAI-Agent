// Prepare a file for sending to the agent.
//
// Phone photos are often 3–8 MB, and the Claude API rejects any single image
// over 5 MB. Large photos are scaled so the long edge is at most 2400 px
// (handwriting stays legible) and re-encoded as JPEG. PDFs and small images are
// sent unchanged.
//
// Note: re-encoding drops EXIF metadata, so photo checks must use the ORIGINAL
// file, never the output of this function.

const MAX_EDGE = 2400
const RESIZE_OVER_BYTES = 1.5 * 1024 * 1024

export function readBase64(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader()
    r.onload = () => resolve(r.result.split(',')[1])
    r.onerror = reject
    r.readAsDataURL(file)
  })
}

function isImage(file) {
  return file.type.startsWith('image/') || /\.(jpe?g|png|webp|gif)$/i.test(file.name)
}

async function shrinkImage(file) {
  const bitmap = await createImageBitmap(file)
  const scale = Math.min(1, MAX_EDGE / Math.max(bitmap.width, bitmap.height))
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(bitmap.width * scale)
  canvas.height = Math.round(bitmap.height * scale)
  canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height)
  bitmap.close?.()
  const blob = await new Promise(res => canvas.toBlob(res, 'image/jpeg', 0.88))
  return blob
}

/** → { file_data, file_type, file_name } ready for the API */
export async function prepareUpload(file) {
  if (isImage(file) && file.size > RESIZE_OVER_BYTES) {
    try {
      const blob = await shrinkImage(file)
      if (blob) {
        return {
          file_data: await readBase64(blob),
          file_type: 'image/jpeg',
          file_name: file.name.replace(/\.(png|webp|gif|jpe?g)$/i, '') + '.jpg',
        }
      }
    } catch {
      // Browser couldn't decode it (e.g. HEIC on some browsers): send as-is
    }
  }
  return { file_data: await readBase64(file), file_type: file.type, file_name: file.name }
}
