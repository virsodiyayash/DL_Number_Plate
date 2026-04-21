import { useMemo, useState } from 'react'

const API_BASE = 'http://localhost:5000'

function App() {
  const [selectedFile, setSelectedFile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  const previewUrl = useMemo(() => {
    if (!selectedFile) return ''
    return URL.createObjectURL(selectedFile)
  }, [selectedFile])

  const handleFileChange = (event) => {
    const file = event.target.files?.[0]
    setSelectedFile(file || null)
    setResult(null)
    setError('')
  }

  const handlePredict = async (event) => {
    event.preventDefault()

    if (!selectedFile) {
      setError('Please choose an image first.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const formData = new FormData()
      formData.append('image', selectedFile)

      const response = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.error || 'Prediction failed')
      }

      setResult(data)
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <div className="orb orb-one" />
      <div className="orb orb-two" />

      <main className="card">
        <h1>Number Plate Recognition</h1>
        <p className="subtitle">Upload a vehicle image and detect plate text using your YOLO + OCR model.</p>

        <form onSubmit={handlePredict} className="upload-form">
          <label htmlFor="imageUpload" className="file-label">
            Choose image
          </label>
          <input
            id="imageUpload"
            type="file"
            accept="image/*"
            onChange={handleFileChange}
          />

          <button type="submit" disabled={loading}>
            {loading ? 'Predicting...' : 'Predict Number Plate'}
          </button>
        </form>

        {error && <p className="error">{error}</p>}

        {previewUrl && (
          <section className="panel">
            <h2>Selected Image</h2>
            <img src={previewUrl} alt="Selected upload" className="preview" />
          </section>
        )}

        {result && (
          <section className="panel">
            <h2>Prediction Result</h2>
            {result.plates?.length ? (
              <ul>
                {result.plates.map((plate) => (
                  <li key={plate}>{plate}</li>
                ))}
              </ul>
            ) : (
              <p>No plate text detected.</p>
            )}

            {result.output_image && (
              <img
                src={`${API_BASE}${result.output_image}`}
                alt="Annotated output"
                className="preview"
              />
            )}
          </section>
        )}
      </main>
    </div>
  )
}

export default App
