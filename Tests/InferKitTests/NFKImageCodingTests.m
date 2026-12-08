//
//  NFKImageCodingTests.m
//  InferKitTests
//
//  The PNG round trip through each representation the contract carries. A drawn CGImage with known
//  pixels is the source; what comes back through the codec must hold the same pixels.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKImageCoding.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

@interface NFKImageCodingTests : XCTestCase
@end

@implementation NFKImageCodingTests

// A 4×3 image: red, green, blue, white across the top row, black elsewhere.
- (CGImageRef)makeTestImage CF_RETURNS_RETAINED
{
	size_t width = 4, height = 3;
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, width, height, 8, width * 4, colorSpace,
												 kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	CGContextSetRGBFillColor(context, 0, 0, 0, 1);
	CGContextFillRect(context, CGRectMake(0, 0, width, height));
	CGFloat colors[4][3] = { {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1} };
	for (size_t x = 0; x < width; x++) {
		CGContextSetRGBFillColor(context, colors[x][0], colors[x][1], colors[x][2], 1);
		// CoreGraphics is y-up: the top row is y == height - 1.
		CGContextFillRect(context, CGRectMake(x, height - 1, 1, 1));
	}
	CGImageRef image = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	return image;
}

- (NSArray<NSNumber *> *)topRowOfPixelBuffer:(CVPixelBufferRef)pixelBuffer
{
	CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
	const uint8_t *row = CVPixelBufferGetBaseAddress(pixelBuffer);   // row 0 is the top in a pixel buffer
	NSMutableArray<NSNumber *> *bgra = [NSMutableArray array];
	for (size_t i = 0; i < CVPixelBufferGetWidth(pixelBuffer) * 4; i++) {
		[bgra addObject:@(row[i])];
	}
	CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
	return bgra;
}

- (NSArray<NSNumber *> *)expectedTopRowBGRA
{
	return @[ @0, @0, @255, @255,   @0, @255, @0, @255,   @255, @0, @0, @255,   @255, @255, @255, @255 ];
}

- (void)testACGImageRoundTripsThroughPNGToAPixelBuffer
{
	CGImageRef source = [self makeTestImage];
	NSData *png = [NFKImageCoding PNGDataForImage:(__bridge id)source];
	XCTAssertNotNil(png);
	const uint8_t *signature = png.bytes;
	XCTAssertEqual(signature[1], 'P');
	XCTAssertEqual(signature[2], 'N');
	XCTAssertEqual(signature[3], 'G');

	CVPixelBufferRef decoded = [NFKImageCoding pixelBufferWithImageData:png];
	XCTAssertTrue(decoded != NULL);
	XCTAssertEqual(CVPixelBufferGetPixelFormatType(decoded), kCVPixelFormatType_32BGRA);
	XCTAssertEqual(CVPixelBufferGetWidth(decoded), 4);
	XCTAssertEqual(CVPixelBufferGetHeight(decoded), 3);
	XCTAssertEqualObjects([self topRowOfPixelBuffer:decoded], [self expectedTopRowBGRA]);
	CVPixelBufferRelease(decoded);
	CGImageRelease(source);
}

- (void)testAPixelBufferEncodesToTheSamePNGPixels
{
	CGImageRef source = [self makeTestImage];
	CVPixelBufferRef pixelBuffer = [NFKImageCoding pixelBufferWithCGImage:source];
	XCTAssertTrue(pixelBuffer != NULL);
	XCTAssertEqualObjects([self topRowOfPixelBuffer:pixelBuffer], [self expectedTopRowBGRA]);

	NSData *png = [NFKImageCoding PNGDataForImage:(__bridge id)pixelBuffer];
	XCTAssertNotNil(png);
	CVPixelBufferRef again = [NFKImageCoding pixelBufferWithImageData:png];
	XCTAssertEqualObjects([self topRowOfPixelBuffer:again], [self expectedTopRowBGRA]);
	CVPixelBufferRelease(again);
	CVPixelBufferRelease(pixelBuffer);
	CGImageRelease(source);
}

- (void)testATextureEncodesToTheSamePNGPixels
{
	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	if (device == nil) {
		XCTSkip("no Metal device");
	}
	CGImageRef source = [self makeTestImage];
	CVPixelBufferRef pixelBuffer = [NFKImageCoding pixelBufferWithCGImage:source];
	MTLTextureDescriptor *descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
																						  width:4 height:3 mipmapped:NO];
	id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
	CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
	[texture replaceRegion:MTLRegionMake2D(0, 0, 4, 3) mipmapLevel:0
				 withBytes:CVPixelBufferGetBaseAddress(pixelBuffer) bytesPerRow:CVPixelBufferGetBytesPerRow(pixelBuffer)];
	CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);

	NSData *png = [NFKImageCoding PNGDataForImage:texture];
	XCTAssertNotNil(png);
	CVPixelBufferRef decoded = [NFKImageCoding pixelBufferWithImageData:png];
	XCTAssertEqualObjects([self topRowOfPixelBuffer:decoded], [self expectedTopRowBGRA]);
	CVPixelBufferRelease(decoded);
	CVPixelBufferRelease(pixelBuffer);
	CGImageRelease(source);
}

- (NSArray<NSNumber *> *)straightPNGPixelsOfTextureWithFormat:(MTLPixelFormat)format bytes:(const uint8_t *)bytes
{
	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	MTLTextureDescriptor *descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:2 height:1 mipmapped:NO];
	id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
	[texture replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:bytes bytesPerRow:8];

	CGImageRef image = [NFKImageCoding CGImageForImage:texture];
	XCTAssertTrue(image != NULL);
	CGImageAlphaInfo alpha = CGImageGetAlphaInfo(image);
	XCTAssertTrue(alpha == kCGImageAlphaFirst || alpha == kCGImageAlphaLast, @"a texture reads as straight color");
	CGImageRelease(image);

	NSData *png = [NFKImageCoding PNGDataForImage:texture];
	CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)png, NULL);
	CGImageRef decoded = CGImageSourceCreateImageAtIndex(source, 0, NULL);
	CFRelease(source);
	XCTAssertEqual(CGImageGetAlphaInfo(decoded), kCGImageAlphaLast);
	CFDataRef data = CGDataProviderCopyData(CGImageGetDataProvider(decoded));
	const uint8_t *pixels = CFDataGetBytePtr(data);
	NSMutableArray<NSNumber *> *rgba = [NSMutableArray array];
	for (size_t i = 0; i < 8; i++) {
		[rgba addObject:@(pixels[i])];
	}
	CFRelease(data);
	CGImageRelease(decoded);
	return rgba;
}

- (void)testATranslucentTextureEncodesItsStraightColorToPNG
{
	if (MTLCreateSystemDefaultDevice() == nil) {
		XCTSkip("no Metal device");
	}
	NSArray<NSNumber *> *expected = @[ @200, @100, @150, @128,   @10, @20, @30, @0 ];
	const uint8_t bgra[8] = { 150, 100, 200, 128,   30, 20, 10, 0 };
	XCTAssertEqualObjects([self straightPNGPixelsOfTextureWithFormat:MTLPixelFormatBGRA8Unorm bytes:bgra], expected,
						  @"color under alpha 128 keeps its value, and color under zero alpha survives");
	const uint8_t rgba[8] = { 200, 100, 150, 128,   10, 20, 30, 0 };
	XCTAssertEqualObjects([self straightPNGPixelsOfTextureWithFormat:MTLPixelFormatRGBA8Unorm bytes:rgba], expected);
}

- (void)testTheDataURLIsBase64PNG
{
	CGImageRef source = [self makeTestImage];
	NSString *url = [NFKImageCoding dataURLForImage:(__bridge id)source];
	XCTAssertTrue([url hasPrefix:@"data:image/png;base64,"]);
	NSData *decoded = [[NSData alloc] initWithBase64EncodedString:[url substringFromIndex:@"data:image/png;base64,".length] options:0];
	XCTAssertEqualObjects(decoded, [NFKImageCoding PNGDataForImage:(__bridge id)source]);
	CGImageRelease(source);
}

- (void)testAnUnsupportedRepresentationAnswersNilRatherThanAWrongPicture
{
	XCTAssertNil([NFKImageCoding PNGDataForImage:@"not an image"]);
	XCTAssertNil([NFKImageCoding dataURLForImage:@[]]);
	XCTAssertTrue([NFKImageCoding pixelBufferWithImageData:[@"not a png" dataUsingEncoding:NSUTF8StringEncoding]] == NULL);

	CVPixelBufferRef gray = NULL;
	CVPixelBufferCreate(kCFAllocatorDefault, 2, 2, kCVPixelFormatType_OneComponent8, NULL, &gray);
	XCTAssertNil([NFKImageCoding PNGDataForImage:(__bridge id)gray], @"a one-channel buffer is not a supported layout");
	CVPixelBufferRelease(gray);
}

#pragma mark Orientation

// A 4×3 picture whose every pixel has its own color, so a turn or a mirror moves a color that a test
// can name. Row 0 is the top; the red channel counts columns and the green channel counts rows.
- (NSData *)PNGOfNumberedPixelsWithOrientation:(NSInteger)orientation
{
	size_t width = 4, height = 3;
	NSMutableData *pixels = [NSMutableData dataWithLength:width * height * 4];
	uint8_t *bytes = pixels.mutableBytes;
	for (size_t row = 0; row < height; row++) {
		for (size_t column = 0; column < width; column++) {
			uint8_t *pixel = bytes + (row * width + column) * 4;
			pixel[0] = (uint8_t)(40 + column * 60);
			pixel[1] = (uint8_t)(40 + row * 80);
			pixel[2] = 20;
			pixel[3] = 255;
		}
	}
	CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
	CGDataProviderRef provider = CGDataProviderCreateWithCFData((__bridge CFDataRef)pixels);
	CGImageRef image = CGImageCreate(width, height, 8, 32, width * 4, space, kCGBitmapByteOrder32Big | (CGBitmapInfo)kCGImageAlphaNoneSkipLast,
									 provider, NULL, false, kCGRenderingIntentDefault);
	CGDataProviderRelease(provider);
	CGColorSpaceRelease(space);
	NSMutableData *png = [NSMutableData data];
	CGImageDestinationRef destination = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)png, CFSTR("public.png"), 1, NULL);
	NSDictionary *properties = orientation > 0 ? @{ (__bridge NSString *)kCGImagePropertyOrientation: @(orientation) } : @{};
	CGImageDestinationAddImage(destination, image, (__bridge CFDictionaryRef)properties);
	XCTAssertTrue(CGImageDestinationFinalize(destination));
	CFRelease(destination);
	CGImageRelease(image);
	return png;
}

/*! The stored column and row of the pixel a pixel buffer holds at a column and row, read back from the
	numbered colors. */
- (NSArray<NSNumber *> *)storedPositionAtColumn:(size_t)column row:(size_t)row ofPixelBuffer:(CVPixelBufferRef)pixelBuffer
{
	CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
	const uint8_t *pixel = (const uint8_t *)CVPixelBufferGetBaseAddress(pixelBuffer)
		+ row * CVPixelBufferGetBytesPerRow(pixelBuffer) + column * 4;
	NSArray<NSNumber *> *position = @[ @((pixel[2] - 40 + 30) / 60), @((pixel[1] - 40 + 40) / 80) ];
	CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
	return position;
}

- (void)testAPhotographStoredOnItsSideDecodesUpright
{
	// Orientation 6 is a portrait photograph from a phone held upright: the stored top row is the
	// picture's right-hand edge, and the stored left column is its top.
	CVPixelBufferRef upright = [NFKImageCoding pixelBufferWithImageData:[self PNGOfNumberedPixelsWithOrientation:6]];
	XCTAssertTrue(upright != NULL);
	XCTAssertEqual(CVPixelBufferGetWidth(upright), 3u, @"the stored 4 × 3 picture is 3 × 4 upright");
	XCTAssertEqual(CVPixelBufferGetHeight(upright), 4u);
	XCTAssertEqualObjects([self storedPositionAtColumn:2 row:0 ofPixelBuffer:upright], (@[ @0, @0 ]), @"stored top left is upright top right");
	XCTAssertEqualObjects([self storedPositionAtColumn:0 row:0 ofPixelBuffer:upright], (@[ @0, @2 ]), @"stored bottom left is upright top left");
	XCTAssertEqualObjects([self storedPositionAtColumn:0 row:3 ofPixelBuffer:upright], (@[ @3, @2 ]), @"stored bottom right is upright bottom left");
	CVPixelBufferRelease(upright);
}

- (void)testEveryOrientationDecodesAsImageIOsOwnTransformDoes
{
	for (NSInteger orientation = 1; orientation <= 8; orientation++) {
		NSData *png = [self PNGOfNumberedPixelsWithOrientation:orientation];
		CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)png, NULL);
		NSDictionary *options = @{ (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
								   (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform: @YES,
								   (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize: @4 };
		CGImageRef transformed = CGImageSourceCreateThumbnailAtIndex(source, 0, (__bridge CFDictionaryRef)options);
		CFRelease(source);
		CVPixelBufferRef expected = [NFKImageCoding pixelBufferWithCGImage:transformed];
		CGImageRelease(transformed);
		CVPixelBufferRef upright = [NFKImageCoding pixelBufferWithImageData:png];
		XCTAssertTrue(upright != NULL && expected != NULL, @"orientation %ld", (long)orientation);
		XCTAssertEqual(CVPixelBufferGetWidth(upright), CVPixelBufferGetWidth(expected), @"orientation %ld", (long)orientation);
		XCTAssertEqual(CVPixelBufferGetHeight(upright), CVPixelBufferGetHeight(expected), @"orientation %ld", (long)orientation);
		for (size_t row = 0; row < CVPixelBufferGetHeight(upright); row++) {
			for (size_t column = 0; column < CVPixelBufferGetWidth(upright); column++) {
				XCTAssertEqualObjects([self storedPositionAtColumn:column row:row ofPixelBuffer:upright],
									  [self storedPositionAtColumn:column row:row ofPixelBuffer:expected],
									  @"orientation %ld at column %zu row %zu", (long)orientation, column, row);
			}
		}
		CVPixelBufferRelease(expected);
		CVPixelBufferRelease(upright);
	}
}

- (void)testAnUprightDecodeKeepsTheStoredSamplesAndTheirLayout
{
	CGImageRef turned = [NFKImageCoding CGImageWithImageData:[self PNGOfNumberedPixelsWithOrientation:8]];
	CGImageRef stored = [NFKImageCoding CGImageWithImageData:[self PNGOfNumberedPixelsWithOrientation:0]];
	XCTAssertTrue(turned != NULL && stored != NULL);
	XCTAssertEqual(CGImageGetWidth(turned), 3u);
	XCTAssertEqual(CGImageGetHeight(turned), 4u);
	XCTAssertEqual(CGImageGetBitsPerPixel(turned), CGImageGetBitsPerPixel(stored));
	XCTAssertEqual(CGImageGetAlphaInfo(turned), CGImageGetAlphaInfo(stored), @"moving pixels premultiplies nothing");
	XCTAssertTrue(CFEqual(CGImageGetColorSpace(turned), CGImageGetColorSpace(stored)));

	// Orientation 8: the stored top row is the picture's left-hand edge, read bottom to top.
	NSData *moved = CFBridgingRelease(CGDataProviderCopyData(CGImageGetDataProvider(turned)));
	NSData *original = CFBridgingRelease(CGDataProviderCopyData(CGImageGetDataProvider(stored)));
	size_t pixelBytes = CGImageGetBitsPerPixel(stored) / 8;
	const uint8_t *topLeft = (const uint8_t *)moved.bytes;
	const uint8_t *storedTopRight = (const uint8_t *)original.bytes + 3 * pixelBytes;
	XCTAssertEqual(memcmp(topLeft, storedTopRight, pixelBytes), 0, @"upright top left is the stored top right, byte for byte");
	CGImageRelease(turned);
	CGImageRelease(stored);
}

- (void)testACGImageHandedInIsReadAsItIs
{
	// ImageIO's own decode leaves the pixels as stored, and a CGImage names no orientation, so the
	// picture a caller hands in is the picture the pixel buffer holds.
	NSData *png = [self PNGOfNumberedPixelsWithOrientation:6];
	CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)png, NULL);
	CGImageRef stored = CGImageSourceCreateImageAtIndex(source, 0, NULL);
	CFRelease(source);
	CVPixelBufferRef pixelBuffer = [NFKImageCoding pixelBufferWithCGImage:stored];
	CGImageRelease(stored);
	XCTAssertEqual(CVPixelBufferGetWidth(pixelBuffer), 4u);
	XCTAssertEqual(CVPixelBufferGetHeight(pixelBuffer), 3u);
	XCTAssertEqualObjects([self storedPositionAtColumn:3 row:2 ofPixelBuffer:pixelBuffer], (@[ @3, @2 ]));
	CVPixelBufferRelease(pixelBuffer);
}

#pragma mark Video pixel formats

- (CVPixelBufferRef)biplanarBufferOfFormat:(OSType)format white:(uint8_t)white black:(uint8_t)black CF_RETURNS_RETAINED
{
	CVPixelBufferRef buffer = NULL;
	NSDictionary *attributes = @{ (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{} };
	CVPixelBufferCreate(kCFAllocatorDefault, 16, 8, format, (__bridge CFDictionaryRef)attributes, &buffer);
	CVPixelBufferLockBaseAddress(buffer, 0);
	uint8_t *luma = CVPixelBufferGetBaseAddressOfPlane(buffer, 0);
	for (size_t row = 0; row < 8; row++) {
		memset(luma + row * CVPixelBufferGetBytesPerRowOfPlane(buffer, 0), row < 4 ? white : black, 16);
	}
	uint8_t *chroma = CVPixelBufferGetBaseAddressOfPlane(buffer, 1);
	for (size_t row = 0; row < 4; row++) {
		memset(chroma + row * CVPixelBufferGetBytesPerRowOfPlane(buffer, 1), 128, 16);
	}
	CVPixelBufferUnlockBaseAddress(buffer, 0);
	return buffer;
}

- (void)testACameraFramesPixelFormatIsConverted
{
	// The top half white and the bottom half black, in each range's own code values.
	NSDictionary<NSNumber *, NSArray<NSNumber *> *> *ranges = @{ @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange): @[ @235, @16 ],
																 @(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange): @[ @255, @0 ] };
	for (NSNumber *format in ranges) {
		CVPixelBufferRef frame = [self biplanarBufferOfFormat:format.unsignedIntValue
														white:ranges[format][0].unsignedCharValue
														black:ranges[format][1].unsignedCharValue];
		CGImageRef image = [NFKImageCoding CGImageForImage:(__bridge id)frame];
		XCTAssertTrue(image != NULL, @"format %@", format);
		CVPixelBufferRef converted = image != NULL ? [NFKImageCoding pixelBufferWithCGImage:image] : NULL;
		CGImageRelease(image);
		CVPixelBufferRelease(frame);
		if (converted == NULL) {
			continue;
		}
		XCTAssertEqual(CVPixelBufferGetWidth(converted), 16u);
		XCTAssertEqual(CVPixelBufferGetHeight(converted), 8u);
		CVPixelBufferLockBaseAddress(converted, kCVPixelBufferLock_ReadOnly);
		const uint8_t *top = CVPixelBufferGetBaseAddress(converted);
		const uint8_t *bottom = top + 7 * CVPixelBufferGetBytesPerRow(converted);
		for (int channel = 0; channel < 3; channel++) {
			XCTAssertGreaterThanOrEqual(top[channel], 250, @"format %@ channel %d", format, channel);
			XCTAssertLessThanOrEqual(bottom[channel], 5, @"format %@ channel %d", format, channel);
		}
		CVPixelBufferUnlockBaseAddress(converted, kCVPixelBufferLock_ReadOnly);
		CVPixelBufferRelease(converted);
	}
}

@end
